package com.donfuldauer.kggml.models

import java.nio.file.Files
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking

/** Concurrent [HuggingFaceResolver.resolve] calls for one file of a [ModelCache] on the real file system. */
class HuggingFaceCacheConcurrencyTest {
    @Test
    fun concurrentResolvesOfOneFileBothSucceed() = runBlocking {
        val dir = Files.createTempDirectory("kggml-sidecar").toFile()
        try {
            val barrier = CyclicBarrier(2)
            val fs = object : ModelFileSystem by JavaModelFileSystem {
                override fun atomicMove(source: String, target: String) {
                    // Lets two unserialized writers both write their file before either moves it; serialized ones never
                    // meet here, so the first times out and goes on.
                    val _ = runCatching { barrier.await(500, TimeUnit.MILLISECONDS) }
                    JavaModelFileSystem.atomicMove(source, target)
                }
            }
            val file = HuggingFaceFile(HubFixtures.REPO, HubFixtures.FILE)
            val results = List(2) {
                async { runCatching { HuggingFaceResolver(HubFixtures.smolVlmHub()).resolve(file, ModelCache(dir.path, fs)) } }
            }.awaitAll()
            assertTrue(results.all { it.isSuccess }, results.mapNotNull { it.exceptionOrNull() }.toString())
            assertEquals(listOf(HubFixtures.FILE + ModelCache.METADATA_SUFFIX), dir.list().orEmpty().toList())
        } finally {
            val _ = dir.deleteRecursively()
        }
    }
}
