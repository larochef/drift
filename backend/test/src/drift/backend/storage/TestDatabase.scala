package drift.backend.storage

import java.nio.file.{Files, Path}

/** A database of its own for one test, in a temporary folder. */
object TestDatabase {

  /** Nothing in it but its schema. */
  def empty(): Database = {
    val nothing = Files.createTempDirectory("drift-nothing")
    importing(nothing, nothing)
  }

  def importing(
      configDir: Path,
      outputsRoot: Path,
      onImported: ImportReport => Unit = _ => ()
  ): Database =
    Database.open(
      Files.createTempDirectory("drift-database").resolve("drift.db"),
      LegacyFiles(configDir, outputsRoot),
      onImported
    )
}
