export interface ExampleStroke {
  sharp: boolean;
  points: [number, number][];
}

export interface DrawExample {
  slug: string;
  ko: string;
  strokes: ExampleStroke[];
}

function round(value: number): number {
  return Math.round(value * 10000) / 10000;
}

function star(): ExampleStroke {
  const points: [number, number][] = [];
  for (let index = 0; index < 10; index += 1) {
    const angle = -Math.PI / 2 + index * (Math.PI / 5);
    const radius = index % 2 === 0 ? 0.4 : 0.16;
    points.push([round(0.5 + radius * Math.cos(angle)), round(0.52 + radius * Math.sin(angle))]);
  }
  const first = points[0];
  if (first) points.push(first);
  return { sharp: true, points };
}

function circle(): ExampleStroke {
  const points: [number, number][] = [];
  for (let index = 0; index <= 36; index += 1) {
    const angle = -Math.PI / 2 + index * ((Math.PI * 2) / 36);
    points.push([round(0.5 + 0.36 * Math.cos(angle)), round(0.5 + 0.36 * Math.sin(angle))]);
  }
  return { sharp: true, points };
}

function smile(): ExampleStroke {
  const points: [number, number][] = [];
  for (let index = 0; index <= 12; index += 1) {
    const angle = 0.2 * Math.PI + index * ((0.6 * Math.PI) / 12);
    points.push([round(0.5 + 0.16 * Math.cos(angle)), round(0.56 + 0.13 * Math.sin(angle))]);
  }
  return { sharp: true, points };
}

export const EXAMPLES: DrawExample[] = [
  { slug: "star", ko: "별", strokes: [star()] },
  {
    slug: "house",
    ko: "집",
    strokes: [
      {
        sharp: true,
        points: [
          [0.22, 0.46],
          [0.78, 0.46],
          [0.78, 0.84],
          [0.22, 0.84],
          [0.22, 0.46],
        ],
      },
      {
        sharp: true,
        points: [
          [0.14, 0.48],
          [0.5, 0.16],
          [0.86, 0.48],
        ],
      },
      {
        sharp: true,
        points: [
          [0.42, 0.84],
          [0.42, 0.62],
          [0.58, 0.62],
          [0.58, 0.84],
        ],
      },
    ],
  },
  {
    slug: "smiley-face",
    ko: "웃는 얼굴",
    strokes: [circle(), { sharp: true, points: [[0.38, 0.44]] }, { sharp: true, points: [[0.62, 0.44]] }, smile()],
  },
];

export const STROKE_RATIO = 0.072;
