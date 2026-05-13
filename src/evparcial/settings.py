from kedro.config import OmegaConfigLoader
from evparcial.hooks import ProjectHooks

CONFIG_LOADER_CLASS = OmegaConfigLoader
HOOKS = (ProjectHooks(),)

CONFIG_LOADER_ARGS = {
    "config_patterns": {
        "catalog": ["catalog*", "catalog*/**", "**/catalog*"],
        "parameters": ["parameters*", "parameters*/**", "**/parameters*"],
        "credentials": ["credentials*", "credentials*/**", "**/credentials*"],
        "globals": ["globals.yml"],
    }
}
