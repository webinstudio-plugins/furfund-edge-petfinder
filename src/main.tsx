import { createRoot } from 'react-dom/client'
import { useState } from 'react'
import { BookHeart, Camera, ChartColumn, ShieldCheck } from 'lucide-react'
import '@fontsource-variable/fraunces/standard.css'
import '@fontsource-variable/fraunces/standard-italic.css'
import '@fontsource-variable/plus-jakarta-sans/index.css'
import '@fontsource-variable/jetbrains-mono/index.css'
import './style.css'
import { useFurFundModels } from './hooks/useFurFundModels'
import { useSessionTelemetry } from './hooks/useSessionTelemetry'
import { Brand, useReveal } from './components/UI'
import { Panorama } from './components/Illustration'
import { Studio } from './components/Studio'
import { Care } from './components/Care'
import { Sponsor } from './components/Sponsor'
import { Deployment } from './components/Deployment'
import { Widget } from './components/Widget'
import './workspaces.css'
import { pets } from './pets'
import type { Models } from './ml/types'

const pages = [
  {
    name: 'PawStudio',
    icon: Camera,
    title: 'PawStudio',
    accent: 'Portrait Lab',
    category: 'PAWSTUDIO · ON-DEVICE VISION',
    description: 'Enhance a pet photo, find its shelter twin and create a shareable care card.',
  },
  {
    name: 'Care Gap',
    icon: BookHeart,
    title: 'Care Gap',
    accent: 'Ledger',
    category: 'CARE-GAP LEDGER · GROUPKFOLD ML',
    description: 'Estimate a pet’s stay and explore how changes to its listing could affect care needs.',
  },
  {
    name: 'Sponsor Pool',
    icon: ShieldCheck,
    title: 'Sponsor',
    accent: 'Matching Pool',
    category: 'SPONSOR MATCHING · ANTI-BOT GUARD',
    description: 'Test sponsor matches against live browser signals and a synthetic traffic sample.',
  },
  {
    name: 'Deployment',
    icon: ChartColumn,
    title: 'Widget &',
    accent: 'Economics',
    category: 'PETFINDER.MY EMBED · $0/1K MAU',
    description: 'Preview a listing widget and estimate how much reaches shelters each month.',
  },
]
function Dashboard({ models }: { models: Models }) {
  const [tab, setTab] = useState(0),
    [intake, setIntake] = useState({ pet: pets[0], id: 0 })
  const [visited, setVisited] = useState([0])
  const session = useSessionTelemetry()
  const ref = useReveal(tab)
  const page = pages[tab]
  function change(i: number) {
    setVisited((v) => (v.includes(i) ? v : [...v, i]))
    setTab(i)
    window.scrollTo(0, 0)
  }
  return (
    <>
      <header className="sticky top-0 z-20 bg-[#FAF6EE]/95 backdrop-blur-sm border-b border-[#E4D9C7]">
        <div className="wrap mast">
          <Brand />
          <nav aria-label="Workspaces">
            {pages.map(({ name, icon: Icon }, i) => (
              <button key={name} onClick={() => change(i)} aria-current={i === tab ? 'page' : undefined}>
                <Icon size={17} />
                {name}
              </button>
            ))}
          </nav>
          <span className="status">
            <i />
            $0.00 / 1K MAU · 42.2 KB gz · 100% In-Browser
          </span>
        </div>
      </header>
      <main className="wrap" ref={ref}>
        <div className="hero" data-reveal>
          <div>
            <div className="eyebrow">{page.category}</div>
            <h1>
              {page.title} <em>{page.accent}</em>
            </h1>
            <p>{page.description}</p>
          </div>
          <Panorama />
        </div>
        <div hidden={tab !== 0}>
          <Studio
            bundle={models.m2}
            session={session}
            openCare={(pet) => {
              setIntake({ pet, id: intake.id + 1 })
              change(1)
            }}
          />
        </div>
        <div hidden={tab !== 1}>
          {visited.includes(1) && <Care key={intake.id} initial={intake.pet} bundle={models.m1} />}
        </div>
        <div hidden={tab !== 2}>
          {visited.includes(2) && <Sponsor active={tab === 2} bundle={models.m3} session={session} />}
        </div>
        <div hidden={tab !== 3}>{visited.includes(3) && <Deployment data={models.summary} />}</div>
        <footer>
          FurFund Edge · PetFinder.my AI Fur Good{' '}
          <span>Simulated transactions only · No payments collected</span>
        </footer>
      </main>
    </>
  )
}
function App() {
  const { models, error, retry } = useFurFundModels()
  if (!models)
    return (
      <main className="wrap py-10">
        <Brand />
        <div role="status" className="skeleton">
          {error ? (
            <>
              {error}
              <button className="primary" onClick={retry}>
                Retry
              </button>
            </>
          ) : (
            'Loading local models…'
          )}
        </div>
      </main>
    )
  if (new URLSearchParams(location.search).get('embed') === '1') return <Widget bundle={models.m1} />
  return <Dashboard models={models} />
}
createRoot(document.getElementById('root')!).render(<App />)
