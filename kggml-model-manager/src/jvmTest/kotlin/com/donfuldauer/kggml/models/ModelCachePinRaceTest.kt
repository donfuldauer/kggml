package com.donfuldauer.kggml.models

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** #387 B009: a pin taken while [ModelCache.trimToSize] is deciding can never see its file deleted afterwards. */
class ModelCachePinRaceTest {
    @Test
    fun pinWaitsForAnInProgressDeletionInsteadOfRacingIt() {
        val fs = FakeFileSystem()
        fs.files["/c/a"] = ByteArray(40)
        fs.files["/c/b"] = ByteArray(40)
        fs.modified["/c/a"] = 1
        fs.modified["/c/b"] = 2
        val cache = ModelCache("/c", fs) { 0L }
        val pinned = CountDownLatch(1)
        var pinner: Thread? = null
        fs.onDelete = { path ->
            if (path == "/c/a" && pinner == null) {
                // Another thread pins "a" while it is being deleted: the pin must wait for the deletion (the pin check
                // and the delete are one step), not slip in between them.
                pinner = thread { cache.pin("a").close().also { pinned.countDown() } }
                assertFalse(pinned.await(200, TimeUnit.MILLISECONDS), "pin() ran inside the pin-check/delete step")
            }
        }

        assertEquals(listOf("a", "b"), cache.trimToSize(0))

        assertTrue(pinned.await(5, TimeUnit.SECONDS))
        pinner?.join()
    }
}
