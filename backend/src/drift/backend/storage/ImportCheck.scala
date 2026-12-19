package drift.backend.storage

import drift.backend.Locations
import drift.backend.outputs.GenerationRecords

import java.nio.file.Files
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** `--check-import`: what importing the files of a drift without a database
  * would give (`LegacyFiles`), tried in a temporary one that is then deleted.
  *
  * Numbers only, and names of fields at most: what it answers can be shown to
  * anyone.
  */
object ImportCheck {

  def run(locations: Locations): List[String] = {
    val folder = Files.createTempDirectory("drift-import-check")
    try {
      var imported = List.empty[String]
      Using.resource(
        Database.open(
          folder.resolve("drift.db"),
          LegacyFiles(locations.configDir, locations.outputsRoot),
          report => imported = report.lines
        )
      ) { database =>
        val unreadable =
          StorageService(database).unreadable ++
            GenerationRecords(database).unreadable
              .map((reason, count) => ("generation", reason, count))
        ("Imported:" :: imported.map(line => s"  $line")) ++
          (if (unreadable.isEmpty)
             List("Every imported record can be read.")
           else
             "Imported, but this drift cannot read them:" ::
               unreadable
                 .map((table, reason, count) => s"  $table: $count, $reason"))
      }
    } finally {
      Using.resource(Files.list(folder))(
        _.iterator.asScala.toList.foreach(Files.deleteIfExists)
      )
      Files.deleteIfExists(folder)
    }
  }
}
