terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  apis = [
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "storage.googleapis.com",
    "secretmanager.googleapis.com",
  ]
}

resource "google_project_service" "enabled" {
  for_each           = toset(local.apis)
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "containers" {
  location      = var.region
  repository_id = "${var.name_prefix}-images"
  format        = "DOCKER"
  description   = "Container images for Vision-Only Autonomous Driving Cloud Run simulation"
  depends_on    = [google_project_service.enabled]
}

resource "google_storage_bucket" "datasets" {
  name                        = "${var.project_id}-${var.name_prefix}-datasets"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false
  depends_on                  = [google_project_service.enabled]
}

resource "google_storage_bucket" "checkpoints" {
  name                        = "${var.project_id}-${var.name_prefix}-checkpoints"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false
  depends_on                  = [google_project_service.enabled]
}

resource "google_service_account" "cloudrun_sa" {
  account_id   = "${var.name_prefix}-runner"
  display_name = "Cloud Run GPU Simulation Prototype Runner"
}

resource "google_storage_bucket_iam_member" "datasets_reader" {
  bucket = google_storage_bucket.datasets.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.cloudrun_sa.email}"
}

resource "google_storage_bucket_iam_member" "checkpoints_reader" {
  bucket = google_storage_bucket.checkpoints.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.cloudrun_sa.email}"
}

resource "google_cloud_run_v2_service" "sim_prototype" {
  name                = "${var.name_prefix}-sim"
  location            = var.region
  deletion_protection = false
  ingress             = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.cloudrun_sa.email
    timeout         = "3600s" # Max Cloud Run WebSocket session duration (60 min)

    gpu_zonal_redundancy_disabled = true
    node_selector {
      accelerator = "nvidia-l4"
    }

    scaling {
      min_instance_count = 0 # Scale-to-zero when idle
      max_instance_count = 1
    }

    max_instance_request_concurrency = var.sim_mode == "carla_headless" ? 1 : 4

    volumes {
      name = "gcs-datasets"
      gcs {
        bucket    = google_storage_bucket.datasets.name
        read_only = true
      }
    }

    volumes {
      name = "gcs-checkpoints"
      gcs {
        bucket    = google_storage_bucket.checkpoints.name
        read_only = true
      }
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      resources {
        cpu_idle          = false
        startup_cpu_boost = true
        limits = {
          cpu              = var.cpu
          memory           = var.memory
          "nvidia.com/gpu" = "1"
        }
      }

      env {
        name  = "SIM_BACKEND"
        value = var.sim_mode == "carla_headless" ? "carla" : "replay_kinematic"
      }
      env {
        name  = "DATA_DIR"
        value = "/mnt/gcs/datasets"
      }
      env {
        name  = "CHECKPOINT_DIR"
        value = "/mnt/gcs/checkpoints"
      }

      volume_mounts {
        name       = "gcs-datasets"
        mount_path = "/mnt/gcs/datasets"
      }
      volume_mounts {
        name       = "gcs-checkpoints"
        mount_path = "/mnt/gcs/checkpoints"
      }

      startup_probe {
        initial_delay_seconds = 10
        timeout_seconds       = 5
        period_seconds        = 10
        failure_threshold     = 24 # Up to 240s budget for CARLA/GPU warmup
        http_get {
          path = "/readyz"
          port = 8080
        }
      }
    }
  }

  depends_on = [
    google_project_service.enabled,
    google_storage_bucket_iam_member.datasets_reader,
    google_storage_bucket_iam_member.checkpoints_reader,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_access" {
  count    = var.allow_unauthenticated ? 1 : 0
  location = google_cloud_run_v2_service.sim_prototype.location
  name     = google_cloud_run_v2_service.sim_prototype.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
