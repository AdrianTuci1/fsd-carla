terraform {
  required_version = ">= 1.6"
  required_providers {
    verda = {
      source  = "verda-cloud/verda"
      version = "~> 1.0"
    }
  }
}

provider "verda" {
  # Configure via VERDA_CLIENT_ID and VERDA_CLIENT_SECRET environment variables
}

resource "verda_ssh_key" "trainer" {
  name       = "${var.name_prefix}-ssh"
  public_key = file(pathexpand(var.ssh_public_key_path))
}

resource "verda_volume" "datasets_nvme" {
  name     = "${var.name_prefix}-nvme-data"
  size     = var.volume_size_gb
  type     = "NVMe"
  location = var.location
}

resource "verda_instance" "gpu_trainer" {
  instance_type = var.instance_type
  image         = "ubuntu-24.04-cuda-12.8-open-docker"
  hostname      = "${var.name_prefix}-trainer"
  description   = "FSD-CARLA cloud training node (Policy + Reality View DiT)"
  location      = var.location
  ssh_key_ids   = [verda_ssh_key.trainer.id]
  volumes       = [verda_volume.datasets_nvme.id]
}
