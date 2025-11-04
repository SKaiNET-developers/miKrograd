package org.mikrograd.samples

fun main() {
    // Run the clustering sample with default parameters
    runClustersSample(
        nSamples = 400,
        noise = 0.2,
        epochs = 1500,
        batchSize = 64,
        lr = 1.0
    )
}
