package drift.backend

import drift.backend.assistant.{AssistantMedia, AssistantProxy}
import drift.backend.auth.AuthTokens
import drift.backend.cache.{CacheInventory, ModelCache}
import drift.backend.civitai.CivitaiClient
import drift.backend.conversion.ConversionManager
import drift.backend.download.*
import drift.backend.generation.*
import drift.backend.huggingface.{HuggingFaceApi, HuggingFaceDownloads}
import drift.backend.lora.LoraManager
import drift.backend.models.DownloadManager
import drift.backend.outputs.*
import drift.backend.postprocess.PostProcessManager
import drift.backend.process.ChildProcesses
import drift.backend.projects.ProjectManager
import drift.backend.routes.*
import drift.backend.runtime.{RuntimeCatalog, RuntimeManager}
import drift.backend.session.*
import drift.backend.storage.*
import drift.backend.upscale.UpscalerManager

import scala.concurrent.duration.DurationInt

import com.typesafe.scalalogging.Logger
import ox.*
import sttp.shared.Identity
import sttp.tapir.server.ServerEndpoint
import sttp.tapir.server.netty.{NettyConfig, NettySocketConfig}
import sttp.tapir.server.netty.sync.*

@main def main(arguments: String*): Unit = arguments.toList match {
  case Nil => serve()
  // Reads, counts and stops: no server, nothing written but temporary files
  case List("--check-import") =>
    ImportCheck.run(Locations.fromEnvironment()).foreach(println)
  case _ =>
    System.err.println(
      "drift takes no argument but --check-import, which tells what importing " +
        "the files of a drift without a database would give"
    )
    sys.exit(2)
}

// One scope for all of drift: every piece of background work is a fork of it
// (`Background`), so none outlives the server.
private def serve(): Unit = supervised {
  val logger = Logger("drift.backend.main")
  val background = Background()
  // Every root drift writes to, resolved once here and handed down: the
  // managers take paths, never defaults (`Locations`).
  val locations = Locations.fromEnvironment()
  logger.info(
    s"""Locations (${locations.appName}):
       |  configuration  ${locations.configDir}
       |  database       ${locations.database}
       |  cache          ${locations.cacheRoot}
       |  runtimes       ${locations.runtimesRoot}
       |  outputs        ${locations.outputsRoot}
       |  HuggingFace    ${locations.huggingFaceRoot}""".stripMargin
  )
  val database = Database.open(
    locations.database,
    LegacyFiles(locations.configDir, locations.outputsRoot)
  )
  val storage = StorageService(database)
  storage.init

  val modelCache = ModelCache(
    driftRoot = locations.cacheRoot,
    huggingFaceRoot = locations.huggingFaceRoot
  )

  val cacheInventory = CacheInventory(modelCache, storage)

  val httpClient = java.net.http.HttpClient
    .newBuilder()
    .followRedirects(java.net.http.HttpClient.Redirect.NORMAL)
    .connectTimeout(java.time.Duration.ofSeconds(30))
    .build()
  val downloader = Downloader(httpClient, StallWatches(background))
  val authTokens = AuthTokens(storage)
  val civitaiClient = CivitaiClient(token = () => authTokens.civitai)
  val huggingFaceDownloads = HuggingFaceDownloads(
    huggingFaceRoot = modelCache.huggingFaceRoot,
    driftRoot = modelCache.driftRoot,
    downloader = downloader,
    client = httpClient,
    token = () => authTokens.huggingFace
  )
  val modelScopeApi =
    drift.backend.modelscope.ModelScopeApi(token = () => authTokens.modelScope)
  val modelScopeDownloads = drift.backend.modelscope.ModelScopeDownloads(
    api = modelScopeApi,
    downloader = downloader,
    root = modelCache.modelScopeRoot
  )
  val downloadManager = DownloadManager(
    storage = storage,
    cache = modelCache,
    civitaiClient = civitaiClient,
    huggingFace = huggingFaceDownloads,
    modelScope = modelScopeDownloads,
    downloader = downloader,
    client = httpClient,
    background = background
  )

  val runtimeCatalog = RuntimeCatalog(githubToken = sys.env.get("GITHUB_TOKEN"))
  val runtimeManager = RuntimeManager(
    storage,
    downloader,
    runtimeCatalog,
    runtimesRoot = locations.runtimesRoot,
    background = background
  )
  runtimeManager.refreshRunner()
  val loraManager = LoraManager(
    storage = storage,
    civitaiClient = civitaiClient,
    huggingFace = huggingFaceDownloads,
    modelScope = modelScopeDownloads,
    downloader = downloader,
    client = httpClient,
    catalog = storage.loraCatalog,
    lorasRoot = locations.lorasRoot,
    background = background
  )
  // before anything is fetched again: a folder that only has to move
  loraManager.settleFolders()
  loraManager.resumeInterrupted()
  val upscalerManager = UpscalerManager(
    storage = storage,
    civitaiClient = civitaiClient,
    downloader = downloader,
    upscaleRoot = locations.upscaleRoot,
    background = background
  )
  upscalerManager.resumeInterrupted()
  val sessionManager = SessionManager(
    storage,
    modelCache,
    runtimeManager,
    readSettings = () => SessionSettings.read(locations.configDir),
    logsRoot = locations.logsRoot,
    lorasRoot = locations.lorasRoot,
    background = background
  )
  val outputsRoot = locations.outputsRoot
  val projectManager = ProjectManager(storage)
  val generationRecords = GenerationRecords(database)
  val generationManager =
    GenerationManager(
      sessionManager,
      projectManager,
      outputsRoot,
      generationRecords,
      background
    )
  val assistantMedia =
    AssistantMedia(
      uploadsRoot = locations.uploadsRoot,
      outputsRoot = outputsRoot
    )
  val assistantProxy = AssistantProxy(
    sessionManager,
    assistantMedia,
    storage,
    locations.lorasRoot
  )
  val generationHistory =
    GenerationHistory(generationRecords, outputsRoot, generationManager.forget)
  val generationImports = GenerationImports(outputsRoot, generationRecords)
  val projectCovers =
    drift.backend.projects.ProjectCovers(
      storage,
      generationRecords,
      outputsRoot
    )
  val generationMoves = GenerationMoves(
    generationRecords,
    generationManager,
    projectManager,
    storage
  )
  // Free play does not survive a restart: whatever the last run left in
  // `outputs/scratch/` was never kept, and the records that pointed at it are
  // gone with the process (`specs/22-free-play-and-scratch-generations.md`).
  generationManager.clearScratch()
  val postProcessManager = PostProcessManager(
    storage = storage,
    outputsRoot = outputsRoot,
    logsRoot = locations.logsRoot,
    records = generationRecords,
    upscalerManager = upscalerManager,
    loraManager = loraManager,
    runtimeManager = runtimeManager,
    sessionManager = sessionManager,
    assistant = assistantProxy,
    background = background
  )

  val conversionManager = ConversionManager(
    storage = storage,
    cache = modelCache,
    runtimeManager = runtimeManager,
    logsRoot = locations.logsRoot,
    background = background
  )

  val apiEndpoints: List[ServerEndpoint[Any, Identity]] =
    architectureEndpoints(storage) ++
      modelEndpoints(storage) ++
      runConfigurationEndpoints(storage) ++
      promptTemplateEndpoints(storage) ++
      cacheEndpoints(storage, modelCache, cacheInventory) ++
      downloadEndpoints(downloadManager) ++
      runtimeEndpoints(storage, runtimeManager, runtimeCatalog) ++
      runtimeRuleEndpoints(storage) ++
      sessionEndpoints(sessionManager, generationManager) ++
      assistantEndpoints(assistantProxy, assistantMedia) ++
      generationEndpoints(
        generationManager,
        OutputPreviews(outputsRoot, locations.cacheRoot),
        StoredGenerationPreferences(storage)
      ) ++
      scratchEndpoints(generationManager) ++
      historyEndpoints(
        generationRecords,
        generationHistory,
        generationImports,
        generationMoves
      ) ++
      projectEndpoints(
        storage,
        generationRecords,
        generationHistory,
        projectCovers
      ) ++
      postProcessEndpoints(postProcessManager) ++
      conversionEndpoints(conversionManager) ++
      loraEndpoints(storage, loraManager) ++
      upscalerEndpoints(upscalerManager) ++
      authEndpoints(storage, authTokens) ++
      fileEndpoints(locations.shown()) ++
      huggingFaceEndpoints(HuggingFaceApi(() => authTokens.huggingFace)) ++
      modelScopeEndpoints(modelScopeApi) ++
      civitaiEndpoints(civitaiClient)

  val machineMonitor =
    MachineMonitor(() => sessionManager.settings.memoryHeadroomWarningPercent)
  machineMonitor.watch(background)

  val statusSocket = statusEndpoint(
    sessionManager = sessionManager,
    downloadManager = downloadManager,
    loraManager = loraManager,
    upscalerManager = upscalerManager,
    runtimeManager = runtimeManager,
    generationManager = generationManager,
    postProcessManager = postProcessManager,
    conversionManager = conversionManager,
    machineMonitor = machineMonitor
  )

  val askMinutes = AssistantProxy.AskTimeout.toMinutes.toInt
  val nettyConfig =
    NettyConfig.default
      // The assistant's reading of a picture for its redraw is one request
      // that is answered when the reading is in, up to six seconds a tile:
      // minutes on a large picture, where five could cut it off.
      .requestTimeout(askMinutes.minutes + 1.minute)
      // A streamed chat is silent while the model prefills its prompt; the
      // 60 s default dropped long prefills on large models. A reading is
      // silent until it is whole.
      .idleTimeout(askMinutes.minutes + 1.minute)
      .socketConfig(NettySocketConfig.default.withReuseAddress)

  val server = NettySyncServer(nettyConfig)
    .addEndpoints(apiEndpoints)
    .addEndpoint(statusSocket)
    .addEndpoint(assistantChatEndpoint(assistantProxy))
    .addEndpoint(sessionLogEndpoint(sessionManager))
    .addEndpoints(frontendEndpoints)
    .host("0.0.0.0")
    .port(4321)
    .start()

  Runtime.getRuntime.addShutdownHook(new Thread({ () =>
    logger.info("Stopping sessions and server")
    // Children first: killing drift must not orphan an sd-server.
    sessionManager.stopAll()
    // And whatever else is running: an sd-cli of an upscale or a conversion.
    ChildProcesses.stopAll()
    server.stop()
    // Last: what was running may have had something left to record
    database.close()
  }))

  logger.info(s"Server started on http://localhost:${server.port}")
  never
}
