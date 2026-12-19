package drift.backend.outputs

import drift.backend.storage.{Database, Records}
import drift.shared.*

import com.typesafe.scalalogging.Logger

/** A recorded generation and the day it is filed under: the folder its files
  * are in. An entry made from another sits with its source, under the source's
  * day rather than the one it was made on (`specs/15`).
  */
final case class Filed(day: String, generation: Generation)

/** What the gallery holds, as the database records it (`specs/12-gallery.md`).
  * The files are beside: an entry is recorded once they are in place.
  *
  * A record this build cannot read is left out with a warning, and stays.
  */
final class GenerationRecords(database: Database) {
  private val logger = Logger[GenerationRecords]

  /** Records a generation under its day, in place of what its id had. */
  def record(generation: Generation, day: String): Unit = {
    database.transaction(
      _.update(
        """INSERT INTO generation (id, day, record) VALUES (?, ?, ?)
          |ON CONFLICT (id) DO UPDATE
          |SET day = excluded.day, record = excluded.record""".stripMargin,
        generation.id,
        day,
        Records.write(generation)
      )
    )
    ()
  }

  /** Forgets a generation filed under a day; false when there was none. */
  def remove(day: String, generationId: String): Boolean =
    database.transaction(
      _.update(
        "DELETE FROM generation WHERE id = ? AND day = ?",
        generationId,
        day
      )
    ) > 0

  /** The days holding a generation the filter keeps, newest first, and how many
    * each holds.
    */
  def days(filter: HistoryFilter = HistoryFilter.none): List[HistoryDay] = {
    val (condition, parameters) = GenerationRecords.where(filter)
    database.transaction(
      _.query(
        s"""SELECT day, count(*) AS count FROM generation
           |WHERE $condition GROUP BY day ORDER BY day DESC""".stripMargin,
        parameters*
      )(row => HistoryDay(row.string("day"), row.int("count")))
    )
  }

  /** One day's generations, newest first; empty for an unknown day. */
  def day(date: String): List[Generation] =
    filed("day = ? ORDER BY submitted_at DESC, id", date).map(_.generation)

  /** The day one generation is filed under, or nothing when none by that id is
    * recorded.
    */
  def dayOf(generationId: String): Option[HistoryDay] =
    database.transaction(
      _.queryOne(
        """SELECT day, count(*) AS count FROM generation
          |WHERE day = (SELECT day FROM generation WHERE id = ?)
          |GROUP BY day""".stripMargin,
        generationId
      )(row => HistoryDay(row.string("day"), row.int("count")))
    )

  /** The generations of a project, newest first. */
  def ofProject(projectId: String): List[Filed] =
    filed("project_id = ? ORDER BY submitted_at DESC, id", projectId)

  def find(day: String, generationId: String): Option[Filed] =
    filed("id = ? AND day = ?", generationId, day).headOption

  /** What was made from a generation: its upscales, redraws and edits. */
  def madeFrom(generationId: String): List[Filed] =
    filed("parent_id = ? ORDER BY submitted_at, id", generationId)

  /** The generation a file of a day is an output of, and which one. */
  def ofOutput(
      day: String,
      fileName: String
  ): Option[(Generation, GenerationOutput)] =
    filed(
      "day = ? AND id IN (SELECT generation_id FROM output WHERE file_name = ?)",
      day,
      fileName
    ).flatMap { case Filed(_, generation) =>
      generation.outputs.find(_.fileName == fileName).map(generation -> _)
    }.headOption

  /** The newest output of a project that is an "image" or a "video". */
  def newestOutput(projectId: String, media: String): Option[GenerationOutput] =
    filed(
      s"""project_id = ? AND ${GenerationRecords.Makes}
         |ORDER BY submitted_at DESC, id LIMIT 1""".stripMargin,
      projectId,
      s"$media/"
    ).flatMap(_.generation.outputs.find(_.mimeType.startsWith(s"$media/")))
      .headOption

  /** The run configurations the gallery's generations were made with, whether
    * or not they still exist.
    */
  def runConfigurations: List[String] =
    database.transaction(
      _.query(
        """SELECT DISTINCT run_configuration_id AS id FROM generation
          |WHERE run_configuration_id <> '' ORDER BY id""".stripMargin
      )(_.string("id"))
    )

  /** The records this build cannot read, by reason, in numbers. */
  def unreadable: List[(String, Int)] =
    database
      .transaction(
        _.query("SELECT record FROM generation")(_.string("record"))
      )
      .flatMap(Records.read[Generation](_).left.toOption)
      .groupMapReduce(identity)(_ => 1)(_ + _)
      .toList
      .sorted

  private def filed(condition: String, parameters: Any*): List[Filed] =
    database
      .transaction(
        _.query(
          s"SELECT id, day, record FROM generation WHERE $condition",
          parameters*
        )(row => (row.string("id"), row.string("day"), row.string("record")))
      )
      .flatMap((id, day, record) =>
        Records
          .read[Generation](record)
          .left
          .map(reason => logger.warn(s"Cannot read generation '$id': $reason"))
          .toOption
          .map(Filed(day, _))
      )
}

object GenerationRecords {

  /** One of its outputs is of a media type starting with the parameter. */
  private val Makes =
    """EXISTS (
      |  SELECT 1 FROM output
      |  WHERE generation_id = generation.id AND instr(mime_type, ?) = 1
      |)""".stripMargin

  /** The filter in SQL, the rules the page applies to what it has loaded
    * (`GalleryFilter`), and its parameters.
    */
  private def where(filter: HistoryFilter): (String, List[Any]) = {
    val conditions = List(
      filter.configuration.map(id => "run_configuration_id = ?" -> List(id)),
      filter.kind.map(kind =>
        (if (kind == "vid_gen") "kind = 'vid_gen'" else "kind <> 'vid_gen'") ->
          Nil
      ),
      filter.media.map(media => Makes -> List(s"$media/")),
      filter.project.map(id => "project_id = ?" -> List(id)),
      Option.when(filter.hideNsfw)(
        """NOT EXISTS (
          |  SELECT 1 FROM project
          |  WHERE project.id = generation.project_id AND project.nsfw
          |)""".stripMargin -> Nil
      ),
      filter.search
        .map(_.trim)
        .filter(_.nonEmpty)
        .map(text =>
          "instr(fold(prompt), ?) > 0" -> List(Database.folded(text))
        )
    ).flatten
    if (conditions.isEmpty) ("true", Nil)
    else (conditions.map(_._1).mkString(" AND "), conditions.flatMap(_._2))
  }
}
