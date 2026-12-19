package drift.backend.storage

import drift.shared.*

import scala.io.Source
import scala.util.control.NonFatal

import com.github.plokhotnyuk.jsoniter_scala.core.*
import com.github.plokhotnyuk.jsoniter_scala.macros.JsonCodecMaker
import com.typesafe.scalalogging.Logger

/** A stored entity as seeding needs it: who owns it, and the text it is stored
  * as (`StorageService.storedRecords`).
  */
private case class StoredRecord(builtIn: Boolean, text: String)

/** The reference ids a seed-once collection has already been given
  * (`StorageService.seedOnce`).
  */
private case class SeededIds(ids: List[String])
private object SeededIds {
  given JsonValueCodec[SeededIds] = JsonCodecMaker.make(storedRecord)
}

/** The entities drift stores, in its database (`specs/38-database.md`). A
  * record this build cannot read is left out with a warning, and stays.
  */
class StorageService(database: Database) {
  private val logger = Logger[StorageService]

  /** `work` as one change: what it reads is what it writes over, and all it
    * writes is kept, or none.
    */
  def transaction[A](work: => A): A = database.transaction(_ => work)

  private def decode[T: JsonValueCodec](
      table: String,
      id: String,
      text: String
  ): Option[T] =
    Records
      .read[T](text)
      .left
      .map(reason => logger.warn(s"Cannot read $table '$id': $reason"))
      .toOption

  /** A settings document as it stands: what was last written, else what it
    * starts as.
    */
  def read[T](document: Document[T]): T =
    setting[T](document.name)(using document.codec).getOrElse(document.initial)

  def write[T](document: Document[T], value: T): T =
    writeSetting[T](document.name, value)(using document.codec)

  private def setting[T: JsonValueCodec](name: String): Option[T] =
    database
      .transaction(
        _.queryOne("SELECT record FROM setting WHERE id = ?", name)(
          _.string("record")
        )
      )
      .flatMap(decode[T]("setting", name, _))

  private def writeSetting[T: JsonValueCodec](name: String, value: T): T = {
    database.transaction(
      _.update(
        """INSERT INTO setting (id, record) VALUES (?, ?)
          |ON CONFLICT (id) DO UPDATE SET record = excluded.record""".stripMargin,
        name,
        Records.write(value)
      )
    )
    value
  }

  def list[T](collection: Collection[T]): List[T] =
    database
      .transaction(
        _.query(
          s"SELECT id, ${collection.record} AS whole FROM ${collection.table} ORDER BY id"
        )(row => (row.string("id"), row.string("whole")))
      )
      .flatMap((id, text) =>
        decode[T](collection.table, id, text)(using collection.codec)
      )

  def get[T](collection: Collection[T], id: String): Option[T] =
    database
      .transaction(
        _.queryOne(
          s"SELECT ${collection.record} AS whole FROM ${collection.table} WHERE id = ?",
          id
        )(_.string("whole"))
      )
      .flatMap(decode[T](collection.table, id, _)(using collection.codec))

  /** True when the entity is stored, even if it no longer decodes into `T`.
    * Callers that only need to know whether an id exists must use this rather
    * than `get(...).isDefined`, which cannot tell a missing entity from an
    * unreadable one.
    */
  def exists(collection: Collection[?], id: String): Boolean =
    database
      .transaction(
        _.queryOne(
          s"SELECT 1 AS found FROM ${collection.table} WHERE id = ?",
          id
        )(_.boolean("found"))
      )
      .isDefined

  def save[T](collection: Collection[T], id: String, value: T): T = {
    database.transaction(
      collection.write(_, id, Records.write(value)(using collection.codec))
    )
    value
  }

  def delete(collection: Collection[?], id: String): Boolean =
    database.transaction(
      _.update(s"DELETE FROM ${collection.table} WHERE id = ?", id)
    ) > 0

  /** The records this build cannot read, by table and reason, in numbers. */
  def unreadable: List[(String, String, Int)] =
    Collections.all.flatMap(unreadableOf(_))

  private def unreadableOf[T](
      collection: Collection[T]
  ): List[(String, String, Int)] =
    database
      .transaction(
        _.query(
          s"SELECT ${collection.record} AS whole FROM ${collection.table}"
        )(_.string("whole"))
      )
      .flatMap(Records.read[T](_)(using collection.codec).left.toOption)
      .groupMapReduce(identity)(_ => 1)(_ + _)
      .toList
      .sorted
      .map((reason, count) => (collection.table, reason, count))

  /** Every stored record of a collection: its `id` to what seeding needs to
    * know — whether it is the user's, and the text it is stored as.
    *
    * Never read through `T`'s codec: the records were written by the previous
    * build, and a field added to the entity since makes every one of them fail
    * to decode — one warning each, about records the next lines rewrite from
    * the reference anyway. `builtIn` outlives any codec.
    */
  private def storedRecords(
      collection: Collection[?]
  ): Map[String, StoredRecord] =
    database
      .transaction(
        _.query(
          s"""SELECT id, record,
             |  coalesce(json_extract(record, '$$.builtIn'), 0) AS built_in
             |FROM ${collection.table}""".stripMargin
        )(row =>
          row.string("id") ->
            StoredRecord(row.boolean("built_in"), row.string("record"))
        )
      )
      .toMap

  /** Seeds one reference file into its collection.
    *
    * A record is written only when it is not already exactly what would be
    * written: the stored text is compared with the text the reference item is
    * written as (`Records.write`). A start where nothing changed writes
    * nothing, and no marker is needed to know that — the records themselves are
    * the record of what was seeded.
    */
  private def seedFromResource[T](
      collection: Collection[T],
      resourcePath: String,
      extractId: T => String
  )(using JsonValueCodec[List[T]]): Unit = {
    val refItems: List[T] = loadResource(resourcePath)
    // A resource that is missing, empty or undecodable must change nothing:
    // the retirement step below would otherwise read "the reference lists no
    // built-ins" and delete every one of them.
    if (refItems.isEmpty) {
      logger.warn(s"$resourcePath read as empty: nothing seeded or retired")
      return
    }
    val stored: Map[String, StoredRecord] = storedRecords(collection)
    def written(item: T) = Records.write(item)(using collection.codec)
    val refIds = refItems.map(extractId).toSet

    // Built-in entities are the reference file's, not the user's: the UI
    // refuses to edit or delete them, so a changed reference (a fixed flag on
    // a built-in architecture) must reach an existing config too. Only an
    // entity the user created under a reference id is left alone.
    val count = refItems.count { item =>
      val id = extractId(item)
      stored.get(id) match {
        case Some(record) if !record.builtIn              => false
        case Some(record) if record.text == written(item) => false
        case _ => save(collection, id, item); true
      }
    }
    if (count > 0)
      logger.info(
        s"seeded $count built-in ${collection.table} from $resourcePath"
      )

    // A built-in that left the reference goes with it: it was never the
    // user's, and a run configuration still pointing at it fails loudly in
    // the UI rather than keeping a retired architecture alive.
    stored
      .collect {
        case (id, record) if record.builtIn && !refIds.contains(id) => id
      }
      .foreach { id =>
        logger.info(s"removing retired built-in ${collection.table} '$id'")
        delete(collection, id)
      }
  }

  /** Seeds each reference item once, then leaves it to the user: edited,
    * deleted, never written again (`specs/46-starter-configurations.md`).
    * Unlike `seedFromResource`, where the reference stays authoritative, the
    * items are ordinary records from the moment they land, so what was already
    * seeded is kept in the setting `seeded-<name>` — the records themselves
    * cannot say it once the user may delete them. An id a record already holds
    * is marked seeded without being written.
    */
  private def seedOnce[T](
      collection: Collection[T],
      /** What its marker is named after. */
      name: String,
      resourcePath: String,
      extractId: T => String
  )(using JsonValueCodec[List[T]]): Unit = {
    val marker = s"seeded-$name"
    val seeded = setting[SeededIds](marker).fold(Set.empty)(_.ids.toSet)
    val fresh = loadResource[T](resourcePath)
      .filterNot(item => seeded.contains(extractId(item)))
    if (fresh.nonEmpty) {
      val written = fresh.count { item =>
        val id = extractId(item)
        val absent = !exists(collection, id)
        if (absent) save(collection, id, item)
        absent
      }
      writeSetting(
        marker,
        SeededIds((seeded ++ fresh.map(extractId)).toList.sorted)
      )
      logger.info(s"seeded $written $name from $resourcePath, once")
    }
  }

  private def loadResource[T](
      resourcePath: String
  )(using JsonValueCodec[List[T]]): List[T] = {
    Option(
      Thread
        .currentThread()
        .getContextClassLoader
        .getResourceAsStream(resourcePath)
    ).map { stream =>
      try {
        val content = Source.fromInputStream(stream, "UTF-8").mkString
        try {
          val items = readFromString[List[T]](content)
          logger.debug(s"Loaded ${items.size} items from $resourcePath")
          items
        } catch {
          case NonFatal(err) =>
            logger.warn(s"Failed to decode $resourcePath: ${err.getMessage}")
            Nil
        }
      } finally stream.close()
    }.getOrElse(Nil)
  }

  def init: Unit = {
    seedFromResource[Architecture](
      Collections.architectures,
      "reference/architectures.json",
      _.id
    )
    // One runnable implementation per built-in architecture's checkpoints
    // (`specs/23-seeded-vendor-models.md`), so a fresh install can assign a
    // configuration without hunting for repo paths. Same rule as above: a
    // model the user created under a reference id is theirs and is left
    // alone, and a built-in that leaves the reference file goes with it.
    seedFromResource[Model](
      Collections.models,
      "reference/models.json",
      _.id
    )
    // The prompts drift puts in front of models (`specs/32-prompt-library.md`):
    // built-ins re-seed like architectures, user variants are copies.
    seedFromResource[PromptTemplate](
      Collections.promptTemplates,
      "reference/prompt-templates.json",
      _.id
    )
    // Starter configurations (`specs/46-starter-configurations.md`): a fresh
    // install launches one once its runtime and weights are there. Seeded once,
    // then the user's to change or delete.
    seedOnce[RunConfiguration](
      Collections.runConfigurations,
      "run-configurations",
      "reference/run-configurations.json",
      _.id
    )
  }

  /** What each build wants and refuses (`specs/16-parameter-resolution.md`).
    * Read straight from the resource, never seeded into the database: these
    * describe upstream builds rather than the user's choices, so there is
    * nothing here for them to edit and nothing to migrate when drift ships a
    * new rule.
    */
  def runtimeRules: List[RuntimeRule] =
    loadResource[RuntimeRule]("reference/runtime-rules.json")

  /** The official LoRAs drift offers to install (`specs/33-lora-sources.md`).
    * Read straight from the resource like the runtime rules: an offer is not
    * the user's until installed, and an installed one is an ordinary entity the
    * user tunes and deletes, so nothing is seeded.
    */
  def loraCatalog: List[Lora] =
    loadResource[Lora]("reference/loras.json")
}
