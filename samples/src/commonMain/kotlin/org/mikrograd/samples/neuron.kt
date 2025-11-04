package org.mikrograd.samples

import org.mikrograd.diff.Neuron
import org.mikrograd.diff.Value
import org.mikrograd.utils.drawDot

fun main() {
    val neuralNetwork = Neuron(2)
    // parameters (two inputs)
    val x = listOf(Value(1.0, label = "x1"), Value(-2.0, label = "x2"))
    val y = neuralNetwork(x)
    // Dump compute graph to DOT (printed to stdout by the library)
    drawDot(y).toFile("neuron.dot")
}