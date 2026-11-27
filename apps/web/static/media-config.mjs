const sprites = {"projectile:box": "./media/sball.png"};
for (let color = 0; color < 10; color++) {
  const slot = String(color).padStart(2, "0");
  sprites[`piece:box:${color}`] = `./media/box${slot}.png`;
  sprites[`piece:circle:${color}`] = `./media/cir${slot}.png`;
  sprites[`piece:triangle:${color}`] = `./media/tri${slot}.png`;
  if (color < 5) sprites[`bonus:circle:${color}`] = `./media/cir${slot}.png`;
}

export default {
  backgrounds: {
    play: "./media/play.png",
    game_over: [[0, "./media/result.png"], [20000, "./media/result-20000.png"]],
    level_completed: "./media/result-20000.png",
  },
  sprites,
  cursor: "./media/pointer.png",
  sounds: {
    activated: "./media/cursor3.wav",
    cleared: "./media/puu89.wav",
    rotten: "./media/buble02.wav",
    game_over: "./media/decide10.wav",
  },
  music: {
    play: ["./media/irisu_01h.mp3", "./media/irisu_02h.mp3", "./media/irisu_03h.mp3"],
    game_over: "./media/irisu_gos1.mp3",
  },
};
