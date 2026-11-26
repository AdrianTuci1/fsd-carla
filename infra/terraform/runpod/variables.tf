variable "name_prefix" {
  type    = string
  default = "fsd-carla"
}

variable "docker_image" {
  type    = string
  default = "ghcr.io/your-org/fsd-carla-train:latest"
}

variable "gpu_type_id" {
  type        = string
  default     = "NVIDIA A100 80GB PCIe"
  description = "RunPod GPU SKU (e.g. 'NVIDIA A100 80GB PCIe' or 'NVIDIA H100 80GB HBM3')"
}

variable "gpu_count" {
  type    = number
  default = 1
}

variable "volume_gb" {
  type    = number
  default = 400
}
