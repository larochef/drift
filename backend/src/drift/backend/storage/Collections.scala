package drift.backend.storage

import drift.shared.*

import com.github.plokhotnyuk.jsoniter_scala.core.JsonValueCodec

/** A collection of stored records: the table they are in, one row a record, and
  * how a record is read and written.
  */
sealed class Collection[T](val table: String)(using
    val codec: JsonValueCodec[T]
) {

  /** A row's whole record, in SQL. */
  private[storage] def record: String = "record"

  private[storage] def write(
      session: Database.Session,
      id: String,
      text: String
  ): Unit = {
    session.update(
      s"""INSERT INTO $table (id, record) VALUES (?, ?)
         |ON CONFLICT (id) DO UPDATE SET record = excluded.record""".stripMargin,
      id,
      text
    )
    ()
  }
}

/** The projects, whose versions are rows of their own: one more version adds
  * one, and leaves the others as they are.
  */
private object ProjectCollection extends Collection[Project]("project") {

  override private[storage] def record: String =
    // json() around the sub-select: what leaves one is text, even JSON
    """json_set(record, '$.versions', json((
      |  SELECT json_group_array(json(v.record) ORDER BY v.number)
      |  FROM prompt_version v WHERE v.project_id = project.id
      |)))""".stripMargin

  override private[storage] def write(
      session: Database.Session,
      id: String,
      text: String
  ): Unit = {
    session.update(
      """INSERT INTO project (id, record)
        |VALUES (?, json_set(?, '$.versions', json('[]')))
        |ON CONFLICT (id) DO UPDATE SET record = excluded.record""".stripMargin,
      id,
      text
    )
    session.update(
      """DELETE FROM prompt_version WHERE project_id = ? AND id NOT IN (
        |  SELECT json_extract(value, '$.id') FROM json_each(?, '$.versions')
        |)""".stripMargin,
      id,
      text
    )
    session.update(
      """INSERT INTO prompt_version (project_id, id, record)
        |SELECT ?, json_extract(value, '$.id'), value
        |FROM json_each(?, '$.versions') WHERE true
        |ON CONFLICT (project_id, id) DO UPDATE SET record = excluded.record
        |WHERE record <> excluded.record""".stripMargin,
      id,
      text
    )
    ()
  }
}

/** One settings document: a single record of the settings, by its name, which
  * starts as `initial` until it is first written.
  */
final class Document[T](val name: String, val initial: T)(using
    val codec: JsonValueCodec[T]
)

/** Every collection drift stores, named once. */
object Collections {
  val architectures: Collection[Architecture] = Collection("architecture")
  val models: Collection[Model] = Collection("model")
  val runConfigurations: Collection[RunConfiguration] = Collection(
    "run_configuration"
  )
  val runtimes: Collection[Runtime] = Collection("runtime")
  val loras: Collection[Lora] = Collection("lora")
  val projects: Collection[Project] = ProjectCollection
  val conversations: Collection[Conversation] = Collection("conversation")
  val promptTemplates: Collection[PromptTemplate] = Collection(
    "prompt_template"
  )
  val authTokens: Collection[AuthToken] = Collection("auth_token")
  val upscalers: Collection[Upscaler] = Collection("upscaler")
  val pausedJobs: Collection[PausedJob] = Collection("paused_job")

  val all: List[Collection[?]] = List(
    architectures,
    models,
    runConfigurations,
    runtimes,
    loras,
    projects,
    conversations,
    promptTemplates,
    authTokens,
    upscalers,
    pausedJobs
  )
}
