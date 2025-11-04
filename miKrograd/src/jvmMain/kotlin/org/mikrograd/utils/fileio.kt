package org.mikrograd.utils

import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.Paths
import java.nio.file.StandardOpenOption

actual fun writeTextFile(filename: String, content: String) {
    val path: Path = Paths.get(filename)
    val parent = path.parent
    if (parent != null) {
        Files.createDirectories(parent)
    }
    Files.write(
        path,
        content.toByteArray(StandardCharsets.UTF_8),
        StandardOpenOption.CREATE,
        StandardOpenOption.TRUNCATE_EXISTING,
        StandardOpenOption.WRITE
    )
}
