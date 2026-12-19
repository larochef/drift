package drift.backend.outputs

import drift.backend.storage.*
import drift.shared.*

import java.nio.file.Files

import utest.*

/** What the gallery asks the database (`GenerationRecords`): the filters are
  * the page's own (`GalleryFilter`), so a day must be listed exactly when the
  * page would show something of it.
  */
object GenerationRecordsTests extends TestSuite {

  private def generation(
      id: String,
      at: Long,
      kind: String = "img_gen",
      mimeType: String = "image/png",
      configuration: String = "c",
      project: Option[String] = None,
      prompt: String = "",
      parent: Option[String] = None
  ): Generation = Generation(
    id = id,
    sessionId = "",
    runConfigurationId = configuration,
    kind = kind,
    status = GenerationStatus.Completed,
    submittedAt = at,
    imageParameters =
      Option.when(prompt.nonEmpty)(ImageGenerationParameters(prompt = prompt)),
    outputs = List(
      GenerationOutput(
        date = "2026-01-01",
        fileName = s"$id-0.${mimeType.split('/').last}",
        url = "",
        mimeType = mimeType,
        format = mimeType.split('/').last
      )
    ),
    derivation = parent.map(id =>
      Derivation(
        parentId = id,
        parentDate = "2026-01-01",
        parentFileName = s"$id-0.png",
        operation = "upscale"
      )
    ),
    importedFileName = None,
    inputSources = Nil,
    warnings = Nil,
    projectId = project
  )

  private def gallery() = {
    val database = TestDatabase.empty()
    val storage = StorageService(database)
    storage.save(Collections.projects, "open", SampleProjects.image("open"))
    storage.save(
      Collections.projects,
      "closed",
      SampleProjects.image("closed", nsfw = true)
    )
    val records = GenerationRecords(database)
    records.record(
      generation("g1-1", 1, project = Some("open"), prompt = "Un ÉTÉ à 100%"),
      "2026-01-01"
    )
    records.record(
      generation("g2-1", 2, project = Some("closed"), prompt = "a_b"),
      "2026-01-02"
    )
    records.record(
      generation("g3-1", 3, "vid_gen", "video/webm", "v"),
      "2026-01-03"
    )
    records.record(
      generation("g4-1", 4, "upscale", "video/mp4", "v", parent = Some("g3-1")),
      "2026-01-03"
    )
    records.record(
      generation("g5-1", 5, "import", configuration = ""),
      "2026-01-04"
    )
    (database, records)
  }

  val tests = Tests {
    test("the days a filter keeps, with how many") {
      val (_, records) = gallery()
      val none = HistoryFilter.none
      def days(filter: HistoryFilter) =
        records
          .days(filter)
          .map(day => day.date.takeRight(1).toInt -> day.count)
      assert(days(none) == List(4 -> 1, 3 -> 2, 2 -> 1, 1 -> 1))
      assert(days(none.copy(configuration = Some("v"))) == List(3 -> 2))
      assert(days(none.copy(kind = Some("vid_gen"))) == List(3 -> 1))
      // an upscaled video is of the other kind, as in the page
      assert(
        days(none.copy(kind = Some("img_gen"))) ==
          List(4 -> 1, 3 -> 1, 2 -> 1, 1 -> 1)
      )
      assert(days(none.copy(media = Some("video"))) == List(3 -> 2))
      assert(
        days(none.copy(media = Some("image"))) == List(4 -> 1, 2 -> 1, 1 -> 1)
      )
      assert(days(none.copy(project = Some("open"))) == List(1 -> 1))
      assert(days(none.copy(hideNsfw = true)) == List(4 -> 1, 3 -> 2, 1 -> 1))
      // whatever the case, accents included; % and _ are only themselves
      assert(days(none.copy(search = Some(" été "))) == List(1 -> 1))
      assert(days(none.copy(search = Some("100%"))) == List(1 -> 1))
      assert(days(none.copy(search = Some("0_"))).isEmpty)
      assert(days(none.copy(search = Some("_"))) == List(2 -> 1))
      assert(
        days(none.copy(search = Some("_"), hideNsfw = true)).isEmpty
      )
      assert(records.runConfigurations == List("c", "v"))
    }
    test("an output names its generation, a source what was made from it") {
      val (_, records) = gallery()
      assert(
        records.ofOutput("2026-01-03", "g4-1-0.mp4").exists(_._1.id == "g4-1")
      )
      assert(records.ofOutput("2026-01-01", "g4-1-0.mp4").isEmpty)
      assert(records.madeFrom("g3-1").map(_.generation.id) == List("g4-1"))
      assert(records.dayOf("g4-1").contains(HistoryDay("2026-01-03", 2)))
      assert(records.dayOf("g8-1").isEmpty)
    }
    test("the newest of a project is of its kind, and a moved one leaves it") {
      val (_, records) = gallery()
      val clip =
        generation("g6-1", 6, "vid_gen", "video/webm", "v", Some("open"))
      records.record(clip, "2026-01-05")
      assert(
        records.newestOutput("open", "image").exists(_.fileName == "g1-1-0.png")
      )
      assert(
        records
          .newestOutput("open", "video")
          .exists(_.fileName == "g6-1-0.webm")
      )
      records.record(clip.copy(projectId = None), "2026-01-05")
      assert(records.newestOutput("open", "video").isEmpty)
      assert(records.days().head == HistoryDay("2026-01-05", 1))
    }
    test("deleting takes the record, the files and the emptied day") {
      val (_, records) = gallery()
      val outputs = Files.createTempDirectory("drift-outputs")
      val day = Files.createDirectories(outputs.resolve("2026-01-01"))
      List("g1-1-0.png", "g1-1-init.png", "g1-1.json").foreach(name =>
        Files.writeString(day.resolve(name), "x")
      )
      val neighbour = Files.writeString(day.resolve("g1-10-0.png"), "x")
      var told = List.empty[String]
      val history = GenerationHistory(records, outputs, id => told ::= id)
      assert(!history.delete("2026-01-02", "g1-1"))
      assert(history.delete("2026-01-01", "g1-1"))
      assert(told == List("g1-1"))
      assert(records.dayOf("g1-1").isEmpty)
      assert(Files.exists(neighbour))
      Files.delete(neighbour)
      // its files gone by hand, an entry can still be deleted
      assert(history.deleteProject("closed") == List("g2-1"))
      assert(!history.delete("2026-01-02", "g2-1"))
    }
  }
}
