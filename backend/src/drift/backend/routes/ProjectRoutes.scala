package drift.backend.routes

import drift.backend.outputs.{GenerationHistory, GenerationRecords}
import drift.backend.storage.{Collections, StorageService}
import drift.shared.*

import sttp.shared.Identity
import sttp.tapir.server.ServerEndpoint

def projectEndpoints(
    storage: StorageService,
    records: GenerationRecords,
    history: GenerationHistory,
    covers: drift.backend.projects.ProjectCovers
): List[ServerEndpoint[Any, Identity]] =
  endpointsFor[Project](
    storage,
    Collections.projects,
    _.id,
    listProjects,
    getProject,
    createProject,
    updateProject,
    deleteProject,
    // The conversation goes with its project: it was scratch about the
    // project, not work to keep (`specs/20`).
    onDeleted = (project: Project) => {
      storage.delete(Collections.conversations, project.id)
      ()
    },
    // The versions and `lastUsedAt` are the backend's own record, appended by
    // `ProjectManager` as generations run. A rename, a brief or the NSFW flag
    // travels as a whole `Project`, and the client's copy of the version list
    // is stale the moment a generation appends to it - honouring it would drop
    // the version that was just created and hand its number out again
    // (`specs/19-projects-and-prompt-versions.md`).
    mergeUpdate = (stored: Project, incoming: Project) =>
      incoming.copy(versions = stored.versions, lastUsedAt = stored.lastUsedAt)
  ) ++ List(
    getConversation.serverLogicSuccess[Identity] { projectId =>
      storage
        .get(Collections.conversations, projectId)
        .getOrElse(Conversation.empty(projectId))
    },
    saveConversation.serverLogicSuccess[Identity] { (projectId, conversation) =>
      val stored = conversation.copy(projectId = projectId)
      // A project deleted meanwhile keeps no conversation behind.
      storage.transaction {
        if (storage.exists(Collections.projects, projectId))
          storage.save(Collections.conversations, projectId, stored)
        else stored
      }
    },
    listProjectGenerations.serverLogicSuccess[Identity] { projectId =>
      records.ofProject(projectId).map(_.generation)
    },
    getProjectCover.serverLogic[Identity] { projectId =>
      covers.cover(projectId).toRight(())
    },
    deleteProjectGenerations.serverLogicSuccess[Identity](
      history.deleteProject
    )
  )
