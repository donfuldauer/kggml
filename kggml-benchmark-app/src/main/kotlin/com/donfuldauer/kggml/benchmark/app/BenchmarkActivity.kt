package com.donfuldauer.kggml.benchmark.app

import android.app.Activity
import android.os.Bundle
import android.widget.TextView

/** Placeholder screen of the benchmark host app: the benchmark itself runs in the instrumentation test. */
class BenchmarkActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(TextView(this).apply { text = "Kggml benchmark host. Run the instrumentation test to benchmark." })
    }
}
