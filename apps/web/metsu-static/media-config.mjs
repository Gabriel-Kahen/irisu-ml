const sprites = {"projectile:box": "./media/sball.png"};
for (let color = 0; color < 10; color++) {
  const slot = String(color).padStart(2, "0");
  [30, 48, 64].forEach((size, frame) => {
    sprites[`piece:box:${color}@${size}`] = `./media/ex_box${slot}_0${frame}.png`;
  });
  [42, 58, 74, 90, 104, 120].forEach((size, frame) => {
    sprites[`piece:circle:${color}@${size}`] = `./media/ex_cir${slot}_0${frame}.png`;
  });
  if (color < 5) sprites[`bonus:circle:${color}`] = `./media/cir${slot}.png`;
}

const play = [[0, "./media/play.png"], [40000, "./media/play-40000.png"], [100000, "./media/play-100000.png"]];
const result = [[0, "./media/result.png"], [40000, "./media/result-40000.png"], [100000, "./media/result-100000.png"]];

export default {
  backgrounds: {play, game_over: result, level_completed: result},
  sprites,
  walls: {
    left: "./media/field_l.png",
    right: "./media/field_r.png",
    bottom: "./media/field_b.png",
  },
  cursor: "./media/pointer.png",
  sounds: {
    activated: "./media/cursor3.wav",
    cleared: "./media/buble03.wav",
    rotten: "./media/buble02.wav",
    game_over: "./media/decide10.wav",
  },
  music: {
    play: ["./media/irisu_04h.mp3", "./media/irisu_05h.mp3", "./media/irisu_06h.mp3"],
    game_over: "./media/i_go05A.mp3",
    level_completed: "./media/i_go03B.mp3",
  },
};
