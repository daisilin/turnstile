variable "github_owner" {
  type    = string
  default = "GymPod"
}

variable "github_repo" {
  type    = string
  default = "turnstile"
}

variable "instance_type" {
  type    = string
  default = "m5.xlarge"
}

variable "runner_version" {
  type    = string
  default = "2.334.0"
}
