variable "project_id" {
  type        = string
  description = "GCP Project ID"
}

variable "region" {
  type        = string
  default     = "us-central1"
  description = "Cloud Run GPU supported region (e.g. us-central1, europe-west4, asia-southeast1)"
}

variable "name_prefix" {
  type        = string
  default     = "fsd-carla"
  description = "Prefix for Cloud Run, Artifact Registry, and GCS resources"
}

variable "sim_mode" {
  type        = string
  default     = "replay"
  description = "Prototyping simulation mode: 'replay' (recommended scale-to-zero) or 'carla_headless'"
  validation {
    condition     = contains(["replay", "carla_headless"], var.sim_mode)
    error_message = "sim_mode must be 'replay' or 'carla_headless'."
  }
}

variable "container_image" {
  type        = string
  description = "Full Artifact Registry image URI (built from Dockerfile.cloudrun-sim or Dockerfile.carla-cloudrun)"
}

variable "cpu" {
  type    = string
  default = "8"
}

variable "memory" {
  type    = string
  default = "32Gi"
}

variable "allow_unauthenticated" {
  type    = bool
  default = true
}
