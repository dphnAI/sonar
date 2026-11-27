target "xpu-base" {
  context    = "."
  dockerfile = "docker/Dockerfile.xpu"
  target     = "sonar-base"
}

target "_xpu" {
  context    = "."
  dockerfile = "docker/Dockerfile.xpu"
  # Build the base in this graph unless the caller supplies an image.
  contexts = {
    sonar-base = "target:xpu-base"
  }
}

target "sonar-openai" {
  inherits = ["_xpu"]
  target   = "sonar-openai"
  tags     = ["sonar-xpu-env"]
}

group "default" { targets = ["sonar-openai"] }
