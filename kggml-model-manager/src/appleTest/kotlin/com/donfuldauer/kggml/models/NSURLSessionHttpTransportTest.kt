package com.donfuldauer.kggml.models

import kotlin.concurrent.atomics.AtomicLong
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.sizeOf
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.IO
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import platform.posix.AF_INET
import platform.posix.SHUT_RDWR
import platform.posix.SOCK_STREAM
import platform.posix.SOL_SOCKET
import platform.posix.SO_NOSIGPIPE
import platform.posix.accept
import platform.posix.bind
import platform.posix.close
import platform.posix.getsockname
import platform.posix.listen
import platform.posix.recv
import platform.posix.send
import platform.posix.setsockopt
import platform.posix.shutdown
import platform.posix.sockaddr_in
import platform.posix.socket
import platform.posix.socklen_tVar

/** [NSURLSessionHttpTransport] against a one-request server on a loopback socket. */
@OptIn(ExperimentalForeignApi::class)
class NSURLSessionHttpTransportTest {
    private fun byteAt(position: Long) = (position * 31 + position / 251).toByte()

    /** Answers one GET with [head] and [bodySize] bytes of [byteAt], then closes the connection. */
    private inner class Server(private val head: String, private val bodySize: Long) : AutoCloseable {
        private val listener = socket(AF_INET, SOCK_STREAM, 0)

        /** Body bytes the system took from the server so far. */
        val sent = AtomicLong(0)
        val url: String

        init {
            memScoped {
                val address = alloc<sockaddr_in>()
                address.sin_len = sizeOf<sockaddr_in>().convert()
                address.sin_family = AF_INET.convert()
                address.sin_addr.s_addr = LOOPBACK
                check(bind(listener, address.ptr.reinterpret(), sizeOf<sockaddr_in>().convert()) == 0) { "bind" }
                check(listen(listener, 1) == 0) { "listen" }
                val length = alloc<socklen_tVar>()
                length.value = sizeOf<sockaddr_in>().convert()
                check(getsockname(listener, address.ptr.reinterpret(), length.ptr) == 0) { "getsockname" }
                val port = address.sin_port.toInt() // in network byte order
                url = "http://127.0.0.1:${((port and 0xFF) shl 8) or (port ushr 8)}/model"
            }
        }

        fun serve(scope: CoroutineScope) = scope.launch(Dispatchers.IO) {
            val connection = accept(listener, null, null)
            if (connection < 0) return@launch // closed without a request
            memScoped {
                val on = alloc<IntVar>()
                on.value = 1
                val _ = setsockopt(connection, SOL_SOCKET, SO_NOSIGPIPE, on.ptr, sizeOf<IntVar>().convert())
            }
            val request = ByteArray(16 * 1024)
            val _ = request.usePinned { recv(connection, it.addressOf(0), request.size.convert(), 0) }
            var open = connection.sendAll(head.encodeToByteArray())
            while (open && sent.load() < bodySize) {
                val from = sent.load()
                val part = ByteArray(minOf(PART.toLong(), bodySize - from).toInt()) { byteAt(from + it) }
                open = connection.sendAll(part)
                if (open) sent.store(from + part.size)
            }
            val _ = shutdown(connection, SHUT_RDWR)
            val _ = close(connection)
        }

        private fun Int.sendAll(bytes: ByteArray): Boolean = bytes.usePinned { pinned ->
            var done = 0
            while (done < bytes.size) {
                val n = send(this, pinned.addressOf(done), (bytes.size - done).convert(), 0).toInt()
                if (n <= 0) return false
                done += n
            }
            true
        }

        override fun close() {
            val _ = close(listener)
        }
    }

    private fun withServer(head: String, bodySize: Long, block: suspend (Server) -> Unit) = runBlocking {
        Server(head, bodySize).use { server ->
            val serving = server.serve(this)
            withTimeout(60.seconds) {
                block(server)
                serving.join()
            }
        }
    }

    private fun ok(length: Long) = "HTTP/1.1 200 OK\r\nContent-Length: $length\r\nX-Test: yes\r\nConnection: close\r\n\r\n"

    @Test
    fun theBodyIsStreamedWhileItIsReadAndPausedWhileItIsNot() = withServer(ok(BIG), BIG) { server ->
        NSURLSessionHttpTransport().get(server.url, mapOf("Range" to "bytes=0-9")) { response ->
            assertEquals(200, response.statusCode)
            assertEquals("yes", response.header("x-test"))
            // Nobody reads: the transfer stops after a few MiB instead of buffering the whole model (#532).
            var before = -1L
            while (before != server.sent.load()) {
                before = server.sent.load()
                delay(500.milliseconds)
            }
            assertTrue(before < BIG / 2, "$before of $BIG bytes were taken without a reader")

            val buffer = ByteArray(100_000)
            var position = 0L
            while (true) {
                val n = response.read(buffer)
                if (n < 0) break
                for (i in 0 until n) if (buffer[i] != byteAt(position + i)) error("wrong byte at ${position + i}")
                position += n
            }
            assertEquals(BIG, position)
            assertEquals(-1, response.read(buffer))
        }
    }

    @Test
    fun returningEarlyCancelsTheTransfer() = withServer(ok(BIG), BIG) { server ->
        val first = NSURLSessionHttpTransport().get(server.url, emptyMap()) { response ->
            val buffer = ByteArray(4)
            assertTrue(response.read(buffer) > 0)
            buffer[0]
        }
        assertEquals(byteAt(0), first)
        // withServer() then waits for the server, whose connection ends without the rest of the body being read.
    }

    @Test
    fun aConnectionLostInTheBodyFailsTheReadAfterWhatArrived() = withServer(ok(5_000), 3_000) { server ->
        val received = ArrayList<Byte>()
        assertFailsWith<DownloadTransportException> {
            NSURLSessionHttpTransport().get(server.url, emptyMap()) { response ->
                val buffer = ByteArray(1_000)
                while (true) {
                    val n = response.read(buffer)
                    if (n < 0) break
                    for (i in 0 until n) received += buffer[i]
                }
            }
        }
        assertContentEquals(ByteArray(received.size) { byteAt(it.toLong()) }, received.toByteArray())
    }

    @Test
    fun anEmptyBodyEndsAtOnce() = withServer(ok(0), 0) { server ->
        assertEquals(-1, NSURLSessionHttpTransport().get(server.url, emptyMap()) { it.read(ByteArray(8)) })
    }

    @Test
    fun anUnreachableServerIsATransportError() {
        val url = Server(ok(0), 0).use { it.url } // closed again: nobody listens there
        val _ = assertFailsWith<DownloadTransportException> {
            runBlocking { NSURLSessionHttpTransport().get(url, emptyMap()) { it.statusCode } }
        }
    }

    private companion object {
        /** 127.0.0.1 in network byte order. */
        const val LOOPBACK = 0x0100007Fu
        const val PART = 64 * 1024
        const val BIG = 64L * 1024 * 1024
    }
}
