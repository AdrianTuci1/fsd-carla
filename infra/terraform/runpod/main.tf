terraform {
  required_version = ">= 1.6"
  required_providers {
    runpod = {
      source  = "decentralized-infrastructure/runpod"
      version = "~> 0.1"
    }
  }
}

provider "runpod" {
  # Configure via RUNPOD_API_KEY environment variable
}

resource "runpod_pod" "trainer" {
  name                 = "${var.name_prefix}-trainer"
  image_name           = var.docker_image
  gpu_type_id          = var.gpu_type_id
  gpu_count            = var.gpu_count
  cloud_type           = "SECURE"
  volume_in_gb         = var.volume_gb
  container_disk_in_gb = 40
  volume_mount_path    = "/workspace/storage"
  ports                = "22/tcp,8888/http"

  env = [
    {
      key   = "HF_HUB_ENABLE_HF_TRANSFER"
      value = "1"
    }
  ]
}
