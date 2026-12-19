package drift.backend.storage

import java.nio.file.*
import java.nio.file.attribute.PosixFilePermissions
import java.sql.*
import java.time.Instant
import java.util.Locale
import java.util.concurrent.locks.ReentrantLock
import scala.collection.mutable.ListBuffer
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scala.util.control.NonFatal

import com.typesafe.scalalogging.Logger
import org.flywaydb.core.Flyway

/** drift's SQLite database (`specs/38-database.md`), its schema brought up to
  * date by Flyway when it opens.
  *
  * One connection, one caller at a time: one user's data, whose requests are
  * short. Plain SQL with `?` parameters; a value is a String, an Int, a Long, a
  * Boolean, bytes, an Option of one, or null.
  */
final class Database(connection: Connection) extends AutoCloseable {
  private val lock = ReentrantLock()
  private val session = Database.Session(connection)

  /** Runs `work` in one transaction: all of it is kept, or none. Inside another
    * transaction of the same thread it is part of that one.
    */
  def transaction[A](work: Database.Session => A): A = {
    lock.lock()
    try
      if (lock.getHoldCount > 1) work(session)
      else {
        connection.setAutoCommit(false)
        try {
          val result = work(session)
          connection.commit()
          result
        } catch {
          case error: Throwable =>
            connection.rollback()
            throw error
        } finally connection.setAutoCommit(true)
      }
    finally lock.unlock()
  }

  override def close(): Unit = {
    lock.lock()
    try connection.close()
    finally lock.unlock()
  }
}

object Database {
  private val logger = Logger("drift.backend.storage")

  /** The database in `file`, made when there is none, its schema brought up to
    * date. `files` is what drift kept before it had a database: imported once,
    * by the schema's second version, which tells `onImported`.
    */
  def open(
      file: Path,
      files: LegacyFiles,
      onImported: ImportReport => Unit = logged
  ): Database = {
    createPrivate(file)
    val flyway = Flyway
      .configure()
      .dataSource(s"jdbc:sqlite:$file", null, null)
      .locations("classpath:db/migration")
      .javaMigrations(ImportFiles(files, onImported))
      .load()
    val before = Option(flyway.info().current()).map(_.getVersion.getVersion)
    if (before.isDefined && flyway.info().pending().nonEmpty)
      backUp(file, before.get)
    val applied = flyway.migrate().migrations.asScala.toList
    if (applied.nonEmpty)
      logger.info(
        s"Database $file: applied " +
          applied.map(m => s"V${m.version} ${m.description}").mkString(", ")
      )
    connect(file)
  }

  private def logged(report: ImportReport): Unit =
    if (!report.isEmpty)
      logger.info(
        report.lines.mkString(
          "Imported what drift kept as files, which stay as they are:\n  ",
          "\n  ",
          ""
        )
      )

  private def connect(file: Path): Database = {
    val connection = DriverManager.getConnection(s"jdbc:sqlite:$file")
    Using.resource(connection.createStatement()) { statement =>
      statement.execute("PRAGMA journal_mode = WAL")
      statement.execute("PRAGMA foreign_keys = ON")
      statement.execute("PRAGMA busy_timeout = 5000")
    }
    // SQLite's own lower() knows ASCII only
    org.sqlite.Function.create(
      connection,
      "fold",
      new org.sqlite.Function {
        override def xFunc(): Unit =
          result(folded(Option(value_text(0)).getOrElse("")))
      }
    )
    Database(connection)
  }

  /** Text as a search compares it, whatever its case; `fold` in SQL. */
  def folded(text: String): String = text.toLowerCase(Locale.ROOT)

  private val OwnerOnly = PosixFilePermissions.fromString("rw-------")

  /** The file exists and is its owner's alone before anything is in it: it
    * holds the sites' tokens. SQLite gives the files beside it the same mode.
    */
  private def createPrivate(file: Path): Unit = {
    Option(file.toAbsolutePath.getParent).foreach(Files.createDirectories(_))
    if (!Files.exists(file)) Files.createFile(file)
    ownerOnly(file)
  }

  private def ownerOnly(file: Path): Unit =
    try Files.setPosixFilePermissions(file, OwnerOnly)
    catch {
      case _: UnsupportedOperationException => ()
      case NonFatal(error)                  =>
        logger.warn(s"$file stays readable by others: ${error.getMessage}")
    }

  /** A whole copy beside the database, in `backups/`, before its schema
    * changes.
    */
  private def backUp(file: Path, version: String): Unit = {
    val folder = file.toAbsolutePath.resolveSibling("backups")
    Files.createDirectories(folder)
    val stamp = Instant.now().toString.replace(":", "-")
    val copy = folder.resolve(s"drift-$stamp-v$version.db")
    // an empty file is one VACUUM INTO accepts, and its mode is already right
    Files.createFile(copy)
    ownerOnly(copy)
    Using.resource(DriverManager.getConnection(s"jdbc:sqlite:$file")) {
      connection =>
        Using.resource(connection.prepareStatement("VACUUM INTO ?")) {
          statement =>
            statement.setString(1, copy.toString)
            statement.execute()
        }
    }
    logger.info(s"Database copied to $copy before its schema changes")
  }

  /** A row as read: its columns by name. */
  final class Row(results: ResultSet) {
    def string(column: String): String = results.getString(column)
    def int(column: String): Int = results.getInt(column)
    def boolean(column: String): Boolean = results.getInt(column) != 0
  }

  final class Session(connection: Connection) {

    def query[A](sql: String, parameters: Any*)(read: Row => A): List[A] =
      Using.resource(prepared(sql, parameters)) { statement =>
        Using.resource(statement.executeQuery()) { results =>
          val rows = ListBuffer.empty[A]
          val row = Row(results)
          while (results.next()) rows += read(row)
          rows.toList
        }
      }

    def queryOne[A](sql: String, parameters: Any*)(read: Row => A): Option[A] =
      query(sql, parameters*)(read).headOption

    /** Runs a statement; the rows it changed. */
    def update(sql: String, parameters: Any*): Int =
      Using.resource(prepared(sql, parameters))(_.executeUpdate())

    /** `work`, all of it or — when it throws — none, the transaction around it
      * going on.
      */
    def attempt[A](work: => A): Either[Throwable, A] = {
      val savepoint = connection.setSavepoint()
      try {
        val result = work
        connection.releaseSavepoint(savepoint)
        Right(result)
      } catch {
        case NonFatal(error) =>
          connection.rollback(savepoint)
          Left(error)
      }
    }

    private def prepared(
        sql: String,
        parameters: Seq[Any]
    ): PreparedStatement = {
      val statement = connection.prepareStatement(sql)
      parameters.zipWithIndex.foreach((value, index) =>
        bind(statement, index + 1, value)
      )
      statement
    }

    private def bind(statement: PreparedStatement, at: Int, value: Any): Unit =
      value match {
        case null           => statement.setNull(at, Types.NULL)
        case None           => statement.setNull(at, Types.NULL)
        case Some(inner)    => bind(statement, at, inner)
        case text: String   => statement.setString(at, text)
        case number: Int    => statement.setInt(at, number)
        case number: Long   => statement.setLong(at, number)
        case truth: Boolean => statement.setInt(at, if (truth) 1 else 0)
        // java.sql has an Array too
        case bytes: scala.Array[Byte] => statement.setBytes(at, bytes)
        case other                    =>
          throw IllegalArgumentException(
            s"No SQL value for a ${other.getClass.getName}"
          )
      }
  }
}
