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
  zone    = var.zone
}

resource "google_compute_firewall" "carla_access" {
  name    = "${var.name_prefix}-gce-carla-fw"
  network = "default"

  allow {
    protocol = "tcp"
    ports    = ["2000", "2001", "2002", "8080"]
  }

  source_ranges = var.allowed_cidrs
  target_tags   = ["fsd-carla-gce"]
}

resource "google_compute_instance" "carla_l4" {
  name         = "${var.name_prefix}-carla-l4"
  machine_type = "g2-standard-8" # Includes 1x NVIDIA L4 (24GB VRAM)
  zone         = var.zone
  tags         = ["fsd-carla-gce"]

  boot_disk {
    initialize_params {
      image = "projects/deeplearning-platform-release/global/images/family/common-cu124-ubuntu-2204"
      size  = 150
      type  = "pd-ssd"
    }
  }

  scheduling {
    preemptible                 = var.use_spot
    automatic_restart           = var.use_spot ? false : true
    provisioning_model          = var.use_spot ? "SPOT" : "STANDARD"
    instance_termination_action = var.use_spot ? "STOP" : null
    on_host_maintenance         = "TERMINATE"
  }

  network_interface {
    network = "default"
    access_config {}
  }

  metadata = {
    install-nvidia-driver = "True"
    startup-script        = <<-EOT
      #!/usr/bin/env bash
      set -euo pipefail
      apt-get update && apt-get install -y vulkan-tools libvulkan1 docker.io
      systemctl enable --now docker
      docker pull carlasim/carla:0.9.15
      docker run -d --restart unless-stopped --gpus all --net=host \
        carlasim/carla:0.9.15 \
        /bin/bash ./CarlaUE4.sh -vulkan -RenderOffScreen -nosound -quality-level=Low
    EOT
  }
}
