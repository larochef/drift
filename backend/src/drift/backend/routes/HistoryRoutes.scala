package drift.backend.routes

import drift.backend.generation.GenerationMoves
import drift.backend.outputs.*
import drift.shared.*

import sttp.shared.Identity
import sttp.tapir.server.ServerEndpoint

def historyEndpoints(
    records: GenerationRecords,
    history: GenerationHistory,
    imports: GenerationImports,
    moves: GenerationMoves
): List[ServerEndpoint[Any, Identity]] = List(
  listHistoryDays.serverLogicSuccess[Identity](records.days),
  // Before the day's: "configurations" would be taken for a date
  listHistoryConfigurations.serverLogicSuccess[Identity](_ =>
    records.runConfigurations
  ),
  listHistoryDay.serverLogicSuccess[Identity](records.day),
  findHistoryGenerationDay.serverLogicSuccess[Identity](records.dayOf),
  deleteHistoryGeneration.serverLogicSuccess[Identity]((date, generationId) =>
    history.delete(date, generationId)
  ),
  importHistoryImage.serverLogic[Identity](imports.importImage),
  importHistoryVideo.serverLogic[Identity]((fileName, upload) =>
    imports.importVideo(fileName, upload.toPath)
  ),
  moveHistoryGenerations.serverLogic[Identity](moves.move)
)
