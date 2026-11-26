output "service_url" {
  value       = google_cloud_run_v2_service.sim_prototype.uri
  description = "Live Split-Screen 360 Reality View Web UI URL"
}

output "artifact_registry_repo" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}"
}

output "datasets_bucket" {
  value = "gs://${google_storage_bucket.datasets.name}"
}

output "checkpoints_bucket" {
  value = "gs://${google_storage_bucket.checkpoints.name}"
}
