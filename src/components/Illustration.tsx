// A small woodcut-style panorama for the masthead.
function Palm({ transform }: { transform: string }) {
  return (
    <g transform={transform}>
      <path d="M-6 0Q-1-40 15-74Q4-36 3 0" fill="#86432a" />
      {[0, 55, 96, 144, 198, 244, 305].map((a, i) => (
        <g key={a} transform={`translate(14 -72) rotate(${a}) scale(${i % 2 ? '.82' : '1'} 1)`}>
          <path
            fill={i % 2 ? '#b56940' : '#964626'}
            d="M0 0Q15-23 49-4L39-5L40-8L38-5L32-6L33-10L30-6L25-5L27-11L23-5L17-4L19-9L15-3L9-2L12-7Z"
          />
        </g>
      ))}
    </g>
  )
}
function Tower({ x }: { x: number }) {
  return (
    <g transform={`translate(${x} 0)`} fill="#c77850">
      <path d="M0 139V77H2V61H4V46H6V37H8L10 15L12 37H14V46H16V61H18V77H20V139" />
      <path d="M5 48H15M3 62H17M1 78H19M0 98H20" stroke="#ac5e3b" strokeWidth="3" />
      {Array.from({ length: 16 }, (_, i) => (
        <path
          key={i}
          d={`M${i < 4 ? 6 : i < 8 ? 4 : 1} ${51 + 4 * i} H${i < 4 ? 14 : i < 8 ? 16 : 19}`}
          stroke="#f2c292"
          strokeWidth="1.4"
        />
      ))}
    </g>
  )
}
export function Panorama() {
  return (
    <svg className="panorama" viewBox="0 0 510 154" aria-hidden="true">
      <defs>
        <linearGradient id="haze">
          <stop stopColor="white" stopOpacity="0" />
          <stop offset=".21" stopColor="white" />
          <stop offset=".85" stopColor="white" />
          <stop offset="1" stopColor="white" stopOpacity="0" />
        </linearGradient>
        <mask id="fade">
          <rect width="510" height="154" fill="url(#haze)" />
        </mask>
        <pattern id="hatch" width="4" height="4" patternUnits="userSpaceOnUse">
          <path d="M0 4L4 0" stroke="#9d4520" strokeOpacity=".4" strokeWidth=".8" />
        </pattern>
      </defs>
      <g mask="url(#fade)">
        <circle cx="282" cy="87" r="60" fill="#f6be68" />
        <circle cx="282" cy="87" r="60" fill="url(#hatch)" opacity=".3" />
        <path fill="#FAF6EE" d="M213 53h93q-35-2-37-6-10-3-14 2ZM284 67h87l-20-4q-17-12-30-2z" />
        <path fill="#f2d9b9" d="M0 134Q95 42 195 97Q258 64 345 81Q419 35 510 120V154H0" />
        <path fill="#e7b58a" d="M0 136L76 95L118 111L165 84L238 119L315 100Q417 74 510 122V154H0" />
        <path
          fill="#d9956b"
          d="M67 144v-29h15v-10h7v-8h6v8h8v24h11V90h16v24h13V83h12v31h58v-17h12V86h5v11h7v17h6v-10h9v35"
        />
        <path fill="none" stroke="#c77850" strokeWidth="4" d="M171 87H205M171 98L188 86L204 98" />
        <Tower x={158} />
        <Tower x={195} />
        <path
          d="M101 105V71L96 65H106L102 71V48M96 62H106"
          fill="#b56440"
          stroke="#b56440"
          strokeWidth="1.6"
        />
        <path fill="#cc7951" d="M0 148Q89 100 195 126Q303 107 404 114L510 140V154H0" />
        <path fill="url(#hatch)" d="M0 148Q89 100 195 126Q303 107 404 114L510 140V154H0" />
        <Palm transform="translate(428 151) scale(-1.12 1.12)" />
        <Palm transform="translate(452 148) scale(.66 .66)" />
        <Palm transform="translate(65 154) scale(.62 .62)" />
        <path fill="#99502e" d="M0 150Q102 131 185 143Q309 113 510 143V155H0" />
        <g stroke="#914323" strokeLinecap="round" fill="none" strokeWidth="2">
          <path d="M230 38q7 1 9 5q2-6 9-8M246 20q5 1 7 4q2-5 7-6M350 48q6 0 8 4q4-6 9-6" />
        </g>
      </g>
      <g fill="#733a27" strokeLinejoin="round">
        <path d="M294 148C293 134 291 125 307 104L311 88Q286 69 309 57Q329 39 349 56Q372 59 352 86L348 101C365 114 366 134 363 151Z" />
        <path
          d="M310 55Q300 50 292 63L284 78Q281 89 295 88L304 75M349 55Q358 52 366 67L374 81Q377 92 362 88L350 75"
          fill="#522c20"
        />
        <path d="M307 94Q326 100 348 91L350 99Q328 108 305 101Z" fill="#df783b" />
        <path
          d="M314 58Q328 51 338 57M303 125Q308 111 313 108M344 107L350 117"
          fill="none"
          stroke="#ae6442"
          strokeWidth="2"
        />
        <path d="M358 146Q392 151 395 125T419 107Q398 110 405 127Q409 161 351 151" />
        <path
          d="M247 149Q245 128 257 114L259 105Q246 98 250 72L264 82Q272 79 279 82L292 72Q297 96 285 105L285 115Q298 132 295 151Z"
          fill="#ad512c"
        />
        <path d="M256 108Q269 112 285 107L286 112Q271 118 256 113Z" fill="#f7ba58" />
        <path
          d="M252 146Q226 150 231 135C236 117 216 114 213 128Q223 121 223 134Q216 157 256 152"
          fill="#ad512c"
        />
        <path fill="#854023" d="M249 127l18 4-18 1m-1 3 15 4-16 1m19-58 4 12 2-13m4 0 1 10 4-9" />
      </g>
    </svg>
  )
}
