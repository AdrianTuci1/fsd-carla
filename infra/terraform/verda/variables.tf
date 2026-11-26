variable "name_prefix" {
  type    = string
  default = "fsd-carla"
}

variable "location" {
  type    = string
  default = "FIN-03"
}

variable "instance_type" {
  type        = string
  default     = "1H100.80S.30V"
  description = "Verda Cloud GPU instance type (e.g. 1H100.80S.30V or 1B200.30V)"
}

variable "volume_size_gb" {
  type    = number
  default = 500
}

variable "ssh_public_key_path" {
  type    = string
  default = "~/.ssh/id_ed25519.pub"
}
