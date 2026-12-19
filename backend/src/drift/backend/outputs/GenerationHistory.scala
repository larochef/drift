package drift.backend.outputs

import java.nio.file.{Files, Path}
import scala.util.Using

import com.typesafe.scalalogging.Logger

/** Deleting from the gallery (`specs/12-gallery.md`): an entry's record goes
  * with its files.
  */
final class GenerationHistory(
    records: GenerationRecords,
    outputsRoot: Path,
    /** Told of a generation deleted, so that whoever still holds it in memory
      * lets it go.
      */
    onDeleted: String => Unit
) {
  private val logger = Logger[GenerationHistory]
  private val files = GenerationFiles(outputsRoot, records)

  /** Removes a generation: its record, and every file it left under its day —
    * outputs, inputs written beside them, and the `<id>.json` of a drift that
    * kept its records there. The in-memory record of a live session is dropped
    * too, so the panel stops showing a result whose file is gone. Answers false
    * when there was nothing by that id under that day.
    */
  def delete(date: String, generationId: String): Boolean =
    if (
      !GenerationHistory.isDate(date) ||
      !GenerationHistory.isGenerationId(generationId)
    ) false
    else {
      val directory = outputsRoot.resolve(date)
      val owned = files.filesOwnedBy(directory, generationId)
      // The record last: were a file to resist, the entry is still there to
      // delete again
      owned.foreach(Files.deleteIfExists)
      val recorded = records.remove(date, generationId)
      if (owned.isEmpty && !recorded) false
      else {
        onDeleted(generationId)
        logger.info(
          s"Deleted generation $generationId ($date): ${owned.size} file(s)"
        )
        if (Files.isDirectory(directory)) {
          val empty = Using.resource(Files.list(directory))(_.findAny.isEmpty)
          if (empty) Files.deleteIfExists(directory)
        }
        true
      }
    }

  /** Removes every generation of a project; the ids that went. */
  def deleteProject(projectId: String): List[String] =
    records
      .ofProject(projectId)
      .filter(filed => delete(filed.day, filed.generation.id))
      .map(_.generation.id)
}

object GenerationHistory {
  private val DatePattern = """\d{4}-\d{2}-\d{2}""".r
  private val GenerationIdPattern = """g\d+-\d+""".r

  def isDate(value: String): Boolean = DatePattern.matches(value)
  def isGenerationId(value: String): Boolean =
    GenerationIdPattern.matches(value)
}
