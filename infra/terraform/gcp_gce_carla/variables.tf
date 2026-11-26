variable "project_id" {
  type = string
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "zone" {
  type    = string
  default = "us-central1-a"
}

variable "name_prefix" {
  type    = string
  default = "fsd-carla"
}

variable "use_spot" {
  type        = bool
  default     = true
  description = "Use Spot pricing (~60-70% cheaper) for Town05 benchmarks and DAgger"
}

variable "allowed_cidrs" {
  type        = list(string)
  default     = ["0.0.0.0/0"]
  description = "Restrict to your IP CIDR in production"
}
