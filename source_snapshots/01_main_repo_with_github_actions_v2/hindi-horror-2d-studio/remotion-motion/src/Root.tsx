import React from "react";
import { Composition } from "remotion";
import { HorrorEpisode } from "./HorrorEpisode";

export const RemotionRoot: React.FC = () => (
  <Composition
    id="HorrorEpisode"
    component={HorrorEpisode}
    durationInFrames={1440}
    fps={24}
    width={1920}
    height={1080}
    defaultProps={{ setBg: "sets/graveyard_gate_night/bg.png", truckImg: "props/pickup_truck_body.png" }}
  />
);
