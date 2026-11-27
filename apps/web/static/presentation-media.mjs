export function createPresentationMedia(config, base) {
  const images = new Map();
  const sounds = new Map();
  const url = path => new URL(path, base).href;

  function loadImage(path) {
    if (!path || images.has(path)) return;
    const image = new Image();
    image.src = url(path);
    images.set(path, image);
  }

  for (const path of Object.values(config.backgrounds ?? {})) loadImage(path);
  for (const path of Object.values(config.sprites ?? {})) loadImage(path);
  loadImage(config.cursor);
  for (const [event, path] of Object.entries(config.sounds ?? {})) {
    sounds.set(event, new Audio(url(path)));
  }

  function imageFor(path) {
    const image = images.get(path);
    return image?.complete && image.naturalWidth && image.naturalHeight ? image : null;
  }

  return {
    backdrop(ctx, ending) {
      const image = imageFor(config.backgrounds?.[ending]) ?? imageFor(config.backgrounds?.play);
      if (image) ctx.drawImage(image, 0, 0, 640, 480);
    },
    body(ctx, body, size) {
      if (!config.sprites) return false;
      const shape = `${body.kind}:${body.shape}`;
      const color = `${shape}:${body.color}`;
      const image = imageFor(config.sprites[`${color}:${body.lifecycle}`]) ??
        imageFor(config.sprites[color]) ?? imageFor(config.sprites[shape]);
      if (!image) return false;
      ctx.drawImage(image, -size / 2, -size / 2, size, size);
      return true;
    },
    cursor(ctx, x, y) {
      const image = imageFor(config.cursor);
      if (!image) return false;
      ctx.drawImage(image, x - image.naturalWidth / 2, y - image.naturalHeight / 2);
      return true;
    },
    sound(event) {
      const audio = sounds.get(event);
      if (!audio) return;
      audio.currentTime = 0;
      audio.play().catch(() => {});
    },
    soundtrack: config.music?.play ? createSoundtrack(config.music, url) : null,
  };
}

function createSoundtrack(tracks, url) {
  const audio = new Audio(url(tracks.play));
  let track = tracks.play;
  let currentRun;
  let active = false;

  function play() {
    audio.play().catch(() => {});
  }

  return {
    start() {
      if (audio.paused) play();
    },
    update(snapshot) {
      const ended = snapshot.observation.terminated || snapshot.observation.truncated;
      const endingTrack = ended && Object.hasOwn(tracks, snapshot.terminal_reason) ?
        tracks[snapshot.terminal_reason] : null;
      const nextTrack = endingTrack || tracks.play;
      const run = `${snapshot.mode}:${snapshot.seed}`;
      const newRun = currentRun !== run;
      const trackChanged = track !== nextTrack;
      const playing = endingTrack ? true : snapshot.running && !ended;
      currentRun = run;

      if (trackChanged) {
        audio.src = url(nextTrack);
        track = nextTrack;
      }
      audio.loop = !endingTrack;
      if (newRun || trackChanged) audio.currentTime = 0;
      if (!playing) {
        if (!audio.paused) audio.pause();
      } else if (!active || newRun || trackChanged) {
        play();
      }
      active = playing;
    },
  };
}
