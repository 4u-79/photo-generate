"""
Module 4: MJCF Scene Generator
Dynamically generates a basic MuJoCo XML (.xml / MJCF) file for each generated view.

Changelog:
  - generate_mjcf now accepts an optional `lighting_variant_paths` list.
    When provided (IC-Light enabled), a commented <asset> block is written
    that lists each lighting-variant texture path so downstream RL scripts can
    hot-swap textures for domain randomization without editing the XML schema.
"""

import xml.etree.ElementTree as ET
import xml.dom.minidom
from pathlib import Path
from typing import List, Optional


class MuJoCoBridge:
    def __init__(self, model_name: str = "sim2real_scene"):
        self.model_name = model_name

    def generate_mjcf(
        self,
        output_path: str,
        T_mujoco,
        quat_mujoco,
        camera_pos: tuple = (0, 0, 0),
        lighting_variant_paths: Optional[List[str]] = None,
    ) -> None:
        """
        Generates an MJCF XML file with camera and geom injected with metric
        spatial data.  Optionally embeds a texture-variant comment block for
        IC-Light domain randomization.

        Args:
            output_path (str): Absolute path to save the .xml file.
            T_mujoco (array-like): [X, Y, Z] translation vector.
            quat_mujoco (array-like): [W, X, Y, Z] rotation quaternion.
            camera_pos (tuple): [X, Y, Z] static camera position.
            lighting_variant_paths (list[str] | None):
                Absolute paths to IC-Light variant PNG textures for this view.
                When supplied, a commented <asset> manifest block is appended
                to the XML so RL scripts can load alternate textures at runtime.
        """
        mujoco = ET.Element("mujoco", model=self.model_name)

        # Compiler configurations
        ET.SubElement(mujoco, "compiler", angle="degree", coordinate="local")

        # Main worldbody
        worldbody = ET.SubElement(mujoco, "worldbody")

        # Illumination
        ET.SubElement(worldbody, "light", directional="true", pos="0 0 3", dir="0 0 -1")

        # Camera
        cam_pos_str = " ".join(map(str, camera_pos))
        ET.SubElement(worldbody, "camera", name="synthetic_cam", pos=cam_pos_str, mode="fixed")

        # Inject computed Spatial Data into Geom
        pos_str  = f"{T_mujoco[0]:.6f} {T_mujoco[1]:.6f} {T_mujoco[2]:.6f}"
        quat_str = (
            f"{quat_mujoco[0]:.6f} {quat_mujoco[1]:.6f} "
            f"{quat_mujoco[2]:.6f} {quat_mujoco[3]:.6f}"
        )

        ET.SubElement(
            worldbody,
            "geom",
            name="target_object",
            type="box",
            size="0.1 0.1 0.1",
            pos=pos_str,
            quat=quat_str,
            rgba="1 1 1 1",
        )

        # Prettify the XML output
        xml_str    = ET.tostring(mujoco, encoding="utf-8")
        parsed_xml = xml.dom.minidom.parseString(xml_str)
        pretty_xml = parsed_xml.toprettyxml(indent="    ")

        # ---------------------------------------------------------------
        # IC-Light texture variant manifest (commented block)
        # Appended when lighting_variant_paths is provided so the base
        # XML schema stays valid while the RL script can parse the comment
        # to discover and hot-swap alternate texture assets.
        # ---------------------------------------------------------------
        if lighting_variant_paths:
            lines = [
                "",
                "<!--",
                "  IC-Light Texture Variants for Domain Randomization",
                "  The RL environment script should iterate over these paths",
                "  and reload the geom material texture between episodes.",
                "",
            ]
            for i, tex_path in enumerate(lighting_variant_paths, start=1):
                abs_tex = Path(tex_path).as_posix()
                lines.append(f'  <texture name="light_variant_{i}" file="{abs_tex}" type="2d"/>')
            lines += ["-->", ""]
            pretty_xml += "\n".join(lines)

        # Save to disk (guarantee parent directory exists)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(pretty_xml)

        print(f"Exported MJCF Scene to: {output_path}")


if __name__ == "__main__":
    bridge = MuJoCoBridge()
    bridge.generate_mjcf(
        "scene.xml",
        T_mujoco=[0.5, 0.0, -1.2],
        quat_mujoco=[1.0, 0.0, 0.0, 0.0],
        lighting_variant_paths=[
            "/data/yolo_dataset/textures/object_front_light1.png",
            "/data/yolo_dataset/textures/object_front_light2.png",
        ],
    )
