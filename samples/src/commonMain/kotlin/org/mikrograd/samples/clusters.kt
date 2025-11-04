package org.mikrograd.samples

import org.mikrograd.data.generator.makeMoons
import org.mikrograd.diff.*
import kotlin.random.Random

class MLPClustering(private val data: Pair<Array<DoubleArray>, IntArray>, private val model: MLP) {
    private val X: Array<DoubleArray> = data.first
    private val y: IntArray = data.second

    // Hinge loss with simple L2 regularization (SVM-style)
    fun loss(batchSize: Int? = null): Pair<Value, Double> {
        val (Xb, yb) = if (batchSize == null) {
            Pair(X.toList(), y.toList())
        } else {
            val bs = batchSize.coerceAtMost(X.size)
            val ri = List(bs) { Random.nextInt(X.size) }
            Pair(ri.map { X[it] }, ri.map { y[it] })
        }

        val scores: List<Value> = Xb.map { xrow -> model(xrow.toList()).first() }

        // Map labels {0,1} -> {-1, +1}
        val labels = yb.map { if (it == 1) 1 else -1 }

        val losses: List<Value> = labels.zip(scores).map { (yi, scorei) -> (1 + (-yi * scorei)).relu() }
        val dataLoss: Value = losses.fold(Value(0.0)) { a, i -> a + i } / losses.size

        val alpha = 1e-4
        val regLoss: Value = model.parameters().fold(Value(0.0)) { acc, p -> acc + p.pow(2.0) } * alpha
        val totalLoss = dataLoss + regLoss

        val accuracy = labels.zip(scores).count { (yi, scorei) -> (yi > 0) == (scorei.data > 0) }.toDouble() / labels.size
        return Pair(totalLoss, accuracy)
    }

    // Simple SGD training loop
    fun train(epochs: Int = 100, batchSize: Int = 32, lr: Double = 1.0, printEvery: Int = 10): List<Pair<Double, Double>> {
        val history = mutableListOf<Pair<Double, Double>>()
        repeat(epochs) { epoch ->
            val (l, accBatch) = loss(batchSize)

            model.zeroGrad()
            l.backward()

            model.parameters().forEach { p ->
                p.data += -lr * p.grad
            }

            // Evaluate on full dataset occasionally
            val (_, fullAcc) = if ((epoch + 1) % printEvery == 0 || epoch == 0 || epoch == epochs - 1) loss(null) else Pair(l, accBatch)
            history += l.data to fullAcc

            if ((epoch + 1) % printEvery == 0 || epoch == 0 || epoch == epochs - 1) {
                println("epoch=${epoch + 1}/$epochs loss=${l.data.format(4)} acc=${(fullAcc * 100).format(2)}%")
            }
        }
        return history
    }

    fun predict(x: DoubleArray): Int {
        val score = model(x.toList()).first().data
        return if (score > 0) 1 else 0
    }

    private fun Double.format(digits: Int): String = this.toString().padStart(digits, '0')
}

// A small, ready-to-run sample demonstrating binary clustering on the "two moons" dataset
fun runClustersSample(
    nSamples: Int = 200,
    noise: Double = 0.1,
    epochs: Int = 200,
    batchSize: Int = 32,
    lr: Double = 1.0
) {
    val (X, y) = makeMoons(nSamples = nSamples, shuffle = true, noise = noise, randomState = 42)
    val model = MLP(2, listOf(16, 16, 1))

    val trainer = MLPClustering(Pair(X, y), model)
    println("Training MLP on makeMoons dataset (n=${'$'}nSamples, noise=${'$'}noise)...")
    val history = trainer.train(epochs = epochs, batchSize = batchSize, lr = lr, printEvery = 20)

    // Final evaluation
    val (_, finalAcc) = trainer.loss(null)
    println("Final accuracy: ${(finalAcc * 100).format(2)}% over $nSamples samples")
}

private fun Double.format(digits: Int): String = this.toString().padStart(digits, '0')