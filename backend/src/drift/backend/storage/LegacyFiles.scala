package drift.backend.storage

import java.nio.ByteBuffer
import java.nio.charset.{CharacterCodingException, StandardCharsets}
import java.nio.file.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scala.util.control.NonFatal

import org.flywaydb.core.api.MigrationVersion
import org.flywaydb.core.api.migration.{Context, JavaMigration}

/** What an import took and what it set aside, in numbers only: a report can be
  * shown to anyone, nothing of the files is in it.
  */
final case class ImportReport(
    /** Table → records it was given. */
    imported: List[(String, Int)],
    /** Reason → files kept in `unimported_file`. */
    setAside: List[(String, Int)]
) {

  /** A drift that starts for the first time. */
  def isEmpty: Boolean = imported.forall(_._2 == 0) && setAside.isEmpty

  def lines: List[String] =
    imported.map((table, count) => s"$table: $count") ++
      (if (setAside.isEmpty) List("set aside: none")
       else
         setAside
           .map((reason, count) => s"set aside, $reason: $count"))
}

/** What drift kept as files before it had a database (`specs/38-database.md`):
  * an entity a JSON file under the configuration directory, a generation a
  * `<id>.json` beside its outputs. Read, never written: the files stay as they
  * are.
  *
  * The records are taken as they are written, through SQL alone: the codecs
  * follow drift as it changes, this import does not. For the same reason it
  * names the tables of the schema's first version itself.
  *
  * No file can make it fail: one that cannot be taken is kept in
  * `unimported_file` with the reason. A folder that cannot be listed does fail,
  * rather than pass for an empty one.
  */
final class LegacyFiles(configDir: Path, outputsRoot: Path) {
  import LegacyFiles.*

  def importInto(session: Database.Session): ImportReport = {
    val entities = Folders.flatMap { (folder, table) =>
      val root = configDir.resolve(folder)
      jsonFiles(root, depth = 8)
        .filterNot(_ == configDir.resolve(HandWritten))
        .map { file =>
          // An id may hold a '/': its file is then in a folder of the folder
          val id = root.relativize(file).toString.stripSuffix(".json")
          take(session, file, table) { text =>
            if (table == "project") project(session, id, text)
            else entity(session, table, id, text)
          }
        }
    }
    val generations = days.flatMap(day =>
      jsonFiles(day, depth = 1).map(file =>
        take(session, file, "generation")(
          generation(session, day.getFileName.toString, _)
        )
      )
    )
    val taken = entities ++ generations
    val counts = taken
      .collect { case Right(table) => table }
      .groupMapReduce(identity)(_ => 1)(_ + _)
    ImportReport(
      (Folders.map(_._2) :+ "generation").map(table =>
        table -> counts.getOrElse(table, 0)
      ),
      taken
        .collect { case Left(reason) => reason }
        .groupMapReduce(identity)(_ => 1)(_ + _)
        .toList
        .sorted
    )
  }

  /** One file into `table`, by `insert`, which answers the rows it added. */
  private def take(session: Database.Session, file: Path, table: String)(
      insert: String => Int
  ): Either[String, String] = {
    val bytes =
      try Some(Files.readAllBytes(file))
      catch { case NonFatal(_) => None }
    val outcome = bytes match {
      case None        => Left("cannot be read")
      case Some(bytes) =>
        decoded(bytes).filterOrElse(isObject(session, _), "not JSON").flatMap {
          text =>
            session.attempt(insert(text)) match {
              case Right(0) => Left(s"its $table id is already taken")
              case Right(_) => Right(table)
              case Left(_)  => Left(s"not a $table")
            }
        }
    }
    outcome.left.foreach(reason =>
      session.update(
        "INSERT OR REPLACE INTO unimported_file (path, reason, content) VALUES (?, ?, ?)",
        file.toString,
        reason,
        bytes
      )
    )
    outcome
  }

  private def entity(
      session: Database.Session,
      table: String,
      id: String,
      text: String
  ): Int =
    session.update(
      s"INSERT INTO $table (id, record) VALUES (?, ?) ON CONFLICT DO NOTHING",
      id,
      text
    )

  private def project(
      session: Database.Session,
      id: String,
      text: String
  ): Int = {
    val added = session.update(
      """INSERT INTO project (id, record)
        |VALUES (?, json_set(?, '$.versions', json('[]')))
        |ON CONFLICT DO NOTHING""".stripMargin,
      id,
      text
    )
    if (added > 0)
      session.update(
        """INSERT INTO prompt_version (project_id, id, record)
          |SELECT ?, json_extract(value, '$.id'), value
          |FROM json_each(?, '$.versions')""".stripMargin,
        id,
        text
      )
    added
  }

  /** Under the day of its folder, which its own date may not be: what is made
    * from another sits with its source.
    */
  private def generation(
      session: Database.Session,
      day: String,
      text: String
  ): Int =
    session.update(
      """INSERT INTO generation (id, day, record)
        |VALUES (json_extract(?, '$.id'), ?, ?)
        |ON CONFLICT DO NOTHING""".stripMargin,
      text,
      day,
      text
    )

  private def isObject(session: Database.Session, text: String): Boolean =
    session
      .queryOne(
        "SELECT CASE WHEN json_valid(?) THEN json_type(?) = 'object' ELSE 0 END AS valid",
        text,
        text
      )(_.boolean("valid"))
      .contains(true)

  private def days: List[Path] =
    if (!Files.isDirectory(outputsRoot)) Nil
    else
      Using.resource(Files.list(outputsRoot))(
        _.iterator.asScala
          .filter(folder =>
            Files.isDirectory(folder) &&
              Day.matches(folder.getFileName.toString)
          )
          .toList
          .sorted
      )

  private def jsonFiles(folder: Path, depth: Int): List[Path] =
    if (!Files.isDirectory(folder)) Nil
    else
      Using.resource(
        Files.walk(folder, depth, FileVisitOption.FOLLOW_LINKS)
      )(
        _.iterator.asScala
          .filter(file =>
            file.toString.endsWith(".json") && !Files.isDirectory(file)
          )
          .toList
          .sorted
      )
}

object LegacyFiles {

  /** The folders of the configuration directory, and each one's table. Its
    * `backups/` hold copies of them all and are no record.
    */
  private val Folders: List[(String, String)] = List(
    "architectures" -> "architecture",
    "models" -> "model",
    "run-configurations" -> "run_configuration",
    "runtimes" -> "runtime",
    "loras" -> "lora",
    "upscalers" -> "upscaler",
    "prompt-templates" -> "prompt_template",
    "auth-tokens" -> "auth_token",
    "post-process-jobs" -> "paused_job",
    "settings" -> "setting",
    "projects" -> "project",
    "conversations" -> "conversation"
  )

  /** The settings the user writes, which drift goes on reading where they are
    * (`SessionSettings`).
    */
  private val HandWritten = "settings/sessions.json"

  private val Day = """\d{4}-\d{2}-\d{2}""".r

  private def decoded(bytes: Array[Byte]): Either[String, String] =
    try
      Right(
        StandardCharsets.UTF_8.newDecoder
          .decode(ByteBuffer.wrap(bytes))
          .toString
      )
    catch { case _: CharacterCodingException => Left("not UTF-8 text") }
}

/** The schema's second version: the files of before, imported (`LegacyFiles`).
  */
final private[storage] class ImportFiles(
    files: LegacyFiles,
    onImported: ImportReport => Unit
) extends JavaMigration {

  override def getVersion: MigrationVersion = MigrationVersion.fromVersion("2")
  override def getDescription: String = "import files"
  override def getChecksum: Integer = null
  override def canExecuteInTransaction: Boolean = true

  override def migrate(context: Context): Unit =
    onImported(files.importInto(Database.Session(context.getConnection)))
}
