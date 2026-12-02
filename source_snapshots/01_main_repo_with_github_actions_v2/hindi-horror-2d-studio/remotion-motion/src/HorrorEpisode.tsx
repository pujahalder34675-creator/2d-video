import React from "react";
import { AbsoluteFill, Img, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig } from "remotion";

export const HorrorEpisode: React.FC<{ setBg: string; truckImg: string }> = ({ setBg, truckImg }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Remotion spring-physics pickup drive-in & stall
  const driveProgress = spring({ frame, fps, config: { damping: 18, stiffness: 45, mass: 1.4 } });
  const truckX = interpolate(driveProgress, [0, 1], [1920, 1280]);
  const zoom = interpolate(frame, [0, 240], [1.0, 1.12], { extrapolateRight: "clamp" });
  const shake = frame >= 95 && frame <= 118 ? Math.sin(frame * 2.8) * 12 : 0;

  return (
    <AbsoluteFill style={{ backgroundColor: "#0b162c", overflow: "hidden" }}>
      <AbsoluteFill style={{ transform: `scale(${zoom}) translate(${shake}px, 0px)` }}>
        <Img src={staticFile(setBg)} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
        <Img
          src={staticFile(truckImg)}
          style={{
            position: "absolute",
            left: truckX,
            top: 720,
            width: 560,
            transform: "scaleX(-1)",
          }}
        />
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
