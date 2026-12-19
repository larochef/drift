package drift.backend.storage

import drift.backend.Locations
import drift.backend.outputs.GenerationRecords
import drift.shared.*

import java.nio.file.attribute.PosixFilePermissions
import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using

import com.github.plokhotnyuk.jsoniter_scala.core.writeToString
import utest.*

/** The import of what drift kept as files (`LegacyFiles`). It runs once, on
  * files nobody has looked at: worth testing for what it must never do — fail,
  * lose a file without a word, or touch one — as much as for what it takes.
  */
object LegacyFilesTests extends TestSuite {

  private def write(root: Path, name: String, text: String): Unit = {
    val file = root.resolve(name)
    Files.createDirectories(file.getParent)
    Files.writeString(file, text)
    ()
  }

  private def generation(
      id: String,
      day: String,
      submittedAt: Long,
      projectId: Option[String] = None
  ): Generation = Generation(
    id = id,
    sessionId = "",
    runConfigurationId = "c",
    kind = "img_gen",
    status = GenerationStatus.Completed,
    submittedAt = submittedAt,
    outputs = List(
      GenerationOutput(
        date = day,
        fileName = s"$id-0.png",
        url = s"/api/outputs/$day/$id-0.png",
        mimeType = "image/png",
        format = "png"
      )
    ),
    importedFileName = None,
    inputSources = Nil,
    warnings = Nil,
    projectId = projectId
  )

  private val token =
    AuthToken("t", "mine", AuthProvider.Civitai, "very-secret", createdAt = 1L)

  /** A drift of before: some of everything, some of it broken. */
  private def legacy(): (Path, Path) = {
    val config = Files.createTempDirectory("legacy-config")
    val outputs = Files.createTempDirectory("legacy-outputs")
    write(config, "schema.json", """{"version":0}""")
    write(config, "auth-tokens/t.json", writeToString(token))
    val version = PromptVersion(
      id = "p-v1",
      number = 1,
      note = "first version",
      parentId = None,
      origin = VersionOrigin.Manual,
      createdAt = 1L,
      runConfigurationId = "c",
      kind = "img_gen",
      imageParameters = None,
      videoParameters = None
    )
    write(
      config,
      "projects/p.json",
      writeToString(SampleProjects.image("p").copy(versions = List(version)))
    )
    write(
      config,
      "conversations/p.json",
      writeToString(Conversation.empty("p"))
    )
    // an id with a slash in it
    write(config, "models/owner/repo.json", """{"id":"owner/repo"}""")
    write(
      config,
      "settings/seeded-run-configurations.json",
      """{"ids":["starter"]}"""
    )
    write(config, "settings/sessions.json", """{"by":"hand"}""")
    write(config, "backups/2026/projects/old.json", "{}")
    // not JSON, cut short as a full disk leaves it
    write(config, "loras/cut.json", """{"id":"cut","label":"very-sec""")
    write(config, "loras/list.json", "[]")
    write(
      outputs,
      "2026-01-01/g1-1.json",
      writeToString(generation("g1-1", "2026-01-01", 1L, Some("gone")))
    )
    // filed with its source, months after it
    write(
      outputs,
      "2026-01-01/g9-1.json",
      writeToString(generation("g9-1", "2026-01-01", 9000000000L))
    )
    // as written before inputs had sources: this drift cannot read it
    write(outputs, "2026-01-02/g2-1.json", """{"id":"g2-1","submitted_at":2}""")
    write(
      outputs,
      "2026-01-03/g1-1.json",
      writeToString(generation("g1-1", "2026-01-03", 3L))
    )
    write(outputs, "2026-01-03/g3-1.json", "{}")
    Files.write(outputs.resolve("2026-01-03/g4-1.json"), Array[Byte](-1, -2))
    write(outputs, "scratch/g5-1.json", "{}")
    (config, outputs)
  }

  private def snapshot(root: Path): Map[String, (List[Byte], Long)] =
    Using.resource(Files.walk(root))(
      _.iterator.asScala
        .filter(Files.isRegularFile(_))
        .map(file =>
          file.toString -> (
            Files.readAllBytes(file).toList,
            Files.getLastModifiedTime(file).toMillis
          )
        )
        .toMap
    )

  val tests = Tests {
    test("everything is taken, or set aside with why, and no file changes") {
      val (config, outputs) = legacy()
      val before = snapshot(config) ++ snapshot(outputs)
      var report = Option.empty[ImportReport]
      val database =
        TestDatabase.importing(config, outputs, done => report = Some(done))
      val storage = StorageService(database)
      val records = GenerationRecords(database)

      assert(storage.list(Collections.authTokens) == List(token))
      val project = storage.get(Collections.projects, "p")
      assert(project.exists(_.versions.map(_.id) == List("p-v1")))
      assert(storage.exists(Collections.conversations, "p"))
      assert(storage.exists(Collections.models, "owner/repo"))
      assert(!storage.exists(Collections.projects, "old"))
      // a derived entry is under its source's day
      assert(records.day("2026-01-01").map(_.id) == List("g9-1", "g1-1"))
      assert(records.ofProject("gone").map(_.generation.id) == List("g1-1"))

      val counts = report.get.imported.toMap
      assert(
        counts("generation") == 3,
        counts("project") == 1,
        counts("model") == 1,
        counts("lora") == 0,
        // what was seeded once; not the one edited by hand
        counts("setting") == 1
      )
      assert(
        report.get.setAside == List(
          "its generation id is already taken" -> 1,
          "not JSON" -> 2,
          "not UTF-8 text" -> 1,
          "not a generation" -> 1
        )
      )
      val kept = database.transaction(
        _.queryOne(
          "SELECT CAST(content AS TEXT) AS text FROM unimported_file WHERE path LIKE '%cut.json'"
        )(_.string("text"))
      )
      assert(kept.contains("""{"id":"cut","label":"very-sec"""))
      assert(snapshot(config) ++ snapshot(outputs) == before)
    }
    test(
      "an import that cannot list a folder keeps nothing, and is tried again"
    ) {
      val (config, outputs) = legacy()
      val file =
        Files.createTempDirectory("drift-database").resolve("drift.db")
      val day = outputs.resolve("2026-01-01")
      def allow(mode: String) =
        Files.setPosixFilePermissions(
          day,
          PosixFilePermissions.fromString(mode)
        )
      allow("---------")
      // root reads it all the same
      if (!Files.isReadable(day)) {
        val failed = scala.util.Try(
          Database.open(file, LegacyFiles(config, outputs), _ => ())
        )
        allow("rwx------")
        assert(failed.isFailure)
        var report = Option.empty[ImportReport]
        val database = Database.open(
          file,
          LegacyFiles(config, outputs),
          done => report = Some(done)
        )
        // nothing of the first try is in the way of the second
        assert(report.get.imported.toMap.apply("generation") == 3)
        assert(report.get.imported.toMap.apply("project") == 1)
        assert(
          report.get.setAside
            .contains("its generation id is already taken" -> 1)
        )
        assert(
          GenerationRecords(database).day("2026-01-01").map(_.id) ==
            List("g9-1", "g1-1")
        )
      } else allow("rwx------")
    }
    test("a starter the user deleted before does not come back") {
      val config = Files.createTempDirectory("legacy-config")
      val fresh = StorageService(TestDatabase.empty())
      fresh.init
      val starters = fresh.list(Collections.runConfigurations).map(_.id)
      assert(starters.nonEmpty)
      write(
        config,
        "settings/seeded-run-configurations.json",
        starters.map(id => s"\"$id\"").mkString("""{"ids":[""", ",", "]}")
      )
      val storage = StorageService(TestDatabase.importing(config, config))
      storage.init
      assert(storage.list(Collections.runConfigurations).isEmpty)
    }
    test("the check gives numbers, never what the files hold") {
      val (config, outputs) = legacy()
      val home = Files.createTempDirectory("legacy-home")
      val locations = Locations.fromEnvironment(
        Map(
          "DRIFT_CONFIG_DIR" -> config.toString,
          "DRIFT_OUTPUTS_ROOT" -> outputs.toString
        ),
        home
      )
      val said = ImportCheck.run(locations)
      assert(said.contains("  generation: 3"))
      assert(said.exists(_.startsWith("  generation: 1, missing required")))
      assert(said.exists(_.startsWith("  model: 1, missing required")))
      List("secret", "owner", "g1-1", "mine", config.toString).foreach(
        private_ => assert(!said.exists(_.contains(private_)))
      )
      assert(!Files.exists(locations.database))
    }
  }
}
