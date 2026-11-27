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

  for (const background of Object.values(config.backgrounds ?? {})) {
    if (typeof background === "string") loadImage(background);
    else for (const [, path] of background) loadImage(path);
  }
  for (const path of Object.values(config.sprites ?? {})) loadImage(path);
  for (const path of Object.values(config.walls ?? {})) loadImage(path);
  loadImage(config.cursor);
  for (const [event, path] of Object.entries(config.sounds ?? {})) {
    sounds.set(event, new Audio(url(path)));
  }

  function imageFor(path) {
    const image = images.get(path);
    return image?.complete && image.naturalWidth && image.naturalHeight ? image : null;
  }

  function backgroundFor(key, score) {
    const background = config.backgrounds?.[key];
    return imageFor(typeof background === "string" ? background :
      (background?.findLast(([minimum]) => score >= minimum) ?? background?.[0])?.[1]);
  }

  const soundtrack = config.music?.play ? createSoundtrack(config.music, url) : null;
  return {
    backdrop(ctx, ending, score = 0) {
      const image = backgroundFor(ending, score) ?? backgroundFor("play", score);
      if (image) ctx.drawImage(image, 0, 0, 640, 480);
    },
    body(ctx, body, size) {
      if (!config.sprites) return false;
      const shape = `${body.kind}:${body.shape}`;
      const color = `${shape}:${body.color}`;
      const image = imageFor(config.sprites[`${color}:${body.lifecycle}`]) ??
        imageFor(config.sprites[`${color}@${body.size}`]) ??
        imageFor(config.sprites[color]) ?? imageFor(config.sprites[shape]);
      if (!image) return false;
      ctx.drawImage(image, -size / 2, -size / 2, size, size);
      return true;
    },
    wall(ctx, side, rect) {
      const image = imageFor(config.walls?.[side]);
      if (!image) return false;
      ctx.drawImage(image, rect.x, rect.y, rect.width, Math.min(rect.height, image.naturalHeight));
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
    bindMute(button) {
      if (!soundtrack && !sounds.size) return;
      button.hidden = false;
      button.addEventListener("click", () => {
        const muted = button.getAttribute("aria-pressed") !== "true";
        button.setAttribute("aria-pressed", String(muted));
        button.textContent = muted ? "Unmute" : "Mute";
        for (const audio of sounds.values()) audio.muted = muted;
        soundtrack?.mute(muted);
      });
    },
    soundtrack,
  };
}

function createSoundtrack(tracks, url) {
  const playlist = typeof tracks.play === "string" ? [tracks.play] : tracks.play;
  let index = Math.floor(Math.random() * playlist.length);
  let track = playlist[index];
  const audio = new Audio(url(track));
  audio.preload = "none";
  audio.volume = .5;
  let currentRun;
  let active = false;
  let ending = false;

  function play() {
    audio.play().catch(() => {});
  }

  audio.addEventListener("ended", () => {
    if (!active || ending) return;
    index = (index + 1) % playlist.length;
    track = playlist[index];
    audio.src = url(track);
    play();
  });

  return {
    mute(muted) {
      audio.muted = muted;
    },
    start() {
      if (audio.paused) play();
    },
    update(snapshot) {
      const ended = snapshot.observation.terminated || snapshot.observation.truncated;
      const endingTrack = ended && Object.hasOwn(tracks, snapshot.terminal_reason) ?
        tracks[snapshot.terminal_reason] : null;
      const run = `${snapshot.mode}:${snapshot.seed}`;
      const newRun = currentRun !== run;
      if (newRun && currentRun !== undefined) index = Math.floor(Math.random() * playlist.length);
      const nextTrack = endingTrack || playlist[index];
      const trackChanged = track !== nextTrack;
      const playing = endingTrack ? true : snapshot.running && !ended;
      currentRun = run;
      ending = Boolean(endingTrack);

      if (trackChanged) {
        audio.src = url(nextTrack);
        track = nextTrack;
      }
      audio.loop = !ending && playlist.length === 1;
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
