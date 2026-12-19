package drift.backend.storage

import drift.shared.*

import java.nio.file.Files
import java.nio.file.attribute.PosixFilePermissions
import scala.jdk.CollectionConverters.*
import scala.util.Using

import utest.*

/** The database itself (`specs/38-database.md`): what a transaction keeps, who
  * can read the file, and how a project's versions are stored apart from it.
  */
object DatabaseTests extends TestSuite {

  private def nothing = {
    val folder = Files.createTempDirectory("drift-nothing")
    LegacyFiles(folder, folder)
  }

  private def names(database: Database): List[String] =
    database.transaction(
      _.query("SELECT id FROM model ORDER BY id")(_.string("id"))
    )

  private def insert(session: Database.Session, id: String): Unit = {
    session.update("INSERT INTO model (id, record) VALUES (?, '{}')", id)
    ()
  }

  val tests = Tests {
    test("only its owner can read it, what SQLite writes beside included") {
      val folder = Files.createTempDirectory("drift-database")
      val file = folder.resolve("drift.db")
      val database = Database.open(file, nothing)
      database.transaction(insert(_, "a"))
      val modes = List("drift.db", "drift.db-wal", "drift.db-shm").map(name =>
        PosixFilePermissions.toString(
          Files.getPosixFilePermissions(folder.resolve(name))
        )
      )
      assert(modes.distinct == List("rw-------"))
      database.close()
    }
    test("opened again, it holds what it held and copies nothing") {
      val folder = Files.createTempDirectory("drift-database")
      val file = folder.resolve("drift.db")
      val first = Database.open(file, nothing)
      first.transaction(insert(_, "a"))
      first.close()
      val second = Database.open(file, nothing)
      assert(names(second) == List("a"))
      assert(!Files.exists(folder.resolve("backups")))
    }
    test("before its schema changes it is copied, as private as itself") {
      val folder = Files.createTempDirectory("drift-database")
      val file = folder.resolve("drift.db")
      val first = Database.open(file, nothing)
      first.transaction { session =>
        insert(session, "a")
        // as a drift that has one migration less left it
        session.update("DELETE FROM flyway_schema_history WHERE version = '2'")
      }
      first.close()
      val second = Database.open(file, nothing)
      assert(names(second) == List("a"))
      val copies = Using.resource(Files.list(folder.resolve("backups")))(
        _.iterator.asScala.toList
      )
      assert(copies.size == 1)
      assert(
        PosixFilePermissions.toString(
          Files.getPosixFilePermissions(copies.head)
        ) == "rw-------"
      )
      assert(names(Database.open(copies.head, nothing)) == List("a"))
    }
    test("a transaction is kept whole or not at all, a nested one with it") {
      val database = TestDatabase.empty()
      val failed = scala.util.Try(database.transaction { session =>
        insert(session, "outer")
        database.transaction(insert(_, "inner"))
        throw IllegalStateException("after the inner one")
      })
      assert(failed.isFailure)
      assert(names(database).isEmpty)
      database.transaction { session =>
        insert(session, "outer")
        database.transaction(insert(_, "inner"))
      }
      assert(names(database) == List("inner", "outer"))
    }
    test(
      "a project's versions come back in order, and only a new one is added"
    ) {
      val database = TestDatabase.empty()
      val storage = StorageService(database)
      def version(number: Int, note: String = "") = PromptVersion(
        id = s"p-v$number",
        number = number,
        note = note,
        parentId = None,
        origin = VersionOrigin.Manual,
        createdAt = number,
        runConfigurationId = "c",
        kind = "img_gen",
        imageParameters = None,
        videoParameters = None
      )
      val project = SampleProjects.image("p")
      def save(versions: List[PromptVersion]) =
        storage.save(
          Collections.projects,
          "p",
          project.copy(versions = versions)
        )
      def changes() = database
        .transaction(
          _.queryOne("SELECT total_changes() AS n")(_.int("n"))
        )
        .get
      // ten and over: by number, not by name
      val twelve = (1 to 12).toList.map(version(_))
      save(twelve)
      assert(
        storage
          .get(Collections.projects, "p")
          .contains(project.copy(versions = twelve))
      )
      val before = changes()
      save(twelve :+ version(13))
      // the project and its new version
      assert(changes() - before == 2)
      save(version(1, "renamed") :: Nil)
      assert(
        storage.list(Collections.projects).flatMap(_.versions) ==
          List(version(1, "renamed"))
      )
      storage.delete(Collections.projects, "p")
      val left = database.transaction(
        _.queryOne("SELECT count(*) AS n FROM prompt_version")(_.int("n"))
      )
      assert(left.contains(0))
    }
  }
}
