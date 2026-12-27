"""Shared instrumentation manifests, images and hashes for the Gather classifier study."""
from importlib.metadata import version
import torch
from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_build import manifest
from .bias_design import CACHED,indices,sites,weights
from .site_assets import images
from .vision_ops import imagesize,pretrained

TYPES={"fp32":torch.float32,"fp16":torch.float16}
FILES=("BIAS.md","bias_call.py","bias_build.py","bias_base.py","bias_design.py","geometry_design.py",
       "vision_ops.py","vision_ops.csv","site_assets.py","flat_assets.py","flat_resources.csv","flat_catalog.py",
       "family_frame.csv","family_frame.py","family_assets.py","family_weights.csv","models.py",
       "framework.py","framework_base.cuh","framework_build.py","framework_frame.py","framework_frame.csv",
       "framework_paddle.py","framework_check.py","driver_graph.py","graph_nodes.py","lm_inputs.py",
       "locked.sh","../pilot/vision_assets.py")


def prepare(run,key,r,smoke):
    network=pretrained(key)
    pixels=imagesize(key)
    cfg,xs=images(network,indices(r),pixels)
    run.write("model",key=key,run=r,pixels=pixels,timm=version("timm"),smoke=smoke,config=cfg,
              weights=weights(key),ids=indices(r),builds=manifest(full=True),corpus=CORPUS_HASH,
              sites=sites(key),cache=key in CACHED)
    return xs
