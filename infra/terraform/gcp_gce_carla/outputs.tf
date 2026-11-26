output "carla_external_ip" {
  value = google_compute_instance.carla_l4.network_interface[0].access_config[0].nat_ip
}
