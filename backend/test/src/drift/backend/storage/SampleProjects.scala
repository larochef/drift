package drift.backend.storage

import drift.shared.*

object SampleProjects {
  def image(id: String, nsfw: Boolean = false): Project = Project(
    id = id,
    label = id,
    brief = "",
    createdAt = 1L,
    lastUsedAt = 1L,
    versions = Nil,
    nsfw = nsfw,
    kind = ProjectKind.Image,
    cover = None,
    assistantTemplateId = None,
    compactionTemplateId = None
  )
}
