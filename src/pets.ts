import type { Model1ProfileInput, Twin } from './ml/types'
export type Pet = { name: string; detail: string; image: string; profile: Model1ProfileInput }
const dog: Model1ProfileInput = {
  Type: 1,
  Age: 60,
  Breed1: 307,
  Breed2: 0,
  Gender: 1,
  Color1: 1,
  Color2: 2,
  Color3: 0,
  MaturitySize: 3,
  FurLength: 1,
  Vaccinated: 3,
  Dewormed: 2,
  Sterilized: 2,
  Health: 2,
  Quantity: 1,
  Fee: 0,
  State: 41324,
  PhotoAmt: 0,
  VideoAmt: 0,
  Description: 'Urgent rescue. A gentle senior stray with a sore paw.',
}
const cat = {
  ...dog,
  Type: 2,
  Age: 24,
  Breed1: 266,
  Gender: 2,
  Color2: 0,
  MaturitySize: 2,
  Health: 1,
  Dewormed: 3,
  Sterilized: 3,
  State: 41327,
  PhotoAmt: 1,
  Description: 'Shy shelter cat looking for a quiet foster home.',
}
const pet = (name: string, detail: string, file: string, profile: Model1ProfileInput): Pet => ({
  name,
  detail,
  image: '/assets/pets/' + file + '.jpg',
  profile,
})
export const pets = [
  pet('Batu', 'Senior Black Kampung Dog', 'batu_senior_black_dog', dog),
  pet('Kopi', 'Low-Light Stray Puppy', 'kopi_poor_light', {
    ...dog,
    Age: 3,
    Color1: 2,
    Color2: 1,
    MaturitySize: 2,
    Health: 1,
    Vaccinated: 2,
    State: 41401,
    PhotoAmt: 1,
    Description: 'Stray puppy rescued near a coffee shop.',
  }),
  pet('Teh Tarik', 'Shy Black Cat', 'tehtarik_shy_cat', cat),
  pet('Oyen', 'Selangor Kitten', 'oyen_bright_portrait', {
    ...cat,
    Age: 2,
    State: 41326,
    Gender: 1,
    Color1: 3,
    Color2: 7,
    MaturitySize: 1,
    PhotoAmt: 6,
    Dewormed: 1,
    Vaccinated: 2,
    Sterilized: 2,
    Description: 'Curious, sweet and playful kitten. Dewormed and litter trained.',
  }),
]
export const samples = [pets[1], pets[3], pets[0], pets[2]]
export function twinPet(t: Twin): Pet {
  const [title, need] = t.shelter_twin_profile.split(' — ')
  const base: Record<string, Pet> = {
    twin_lowlight_kennel: pets[2],
    twin_warm_closeup: pets[0],
    twin_wide_room: { ...pets[3], profile: { ...pets[3].profile, Quantity: 2, Gender: 3 } },
    twin_outdoor_sunlit: {
      ...pets[1],
      profile: { ...dog, Age: 28, Health: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 1, PhotoAmt: 5 },
    },
    twin_framed_card: { ...pets[2], profile: { ...cat, Age: 84, Health: 2, Color1: 2 } },
    twin_crisp_studio: { ...pets[3], profile: { ...pets[3].profile, Dewormed: 2, Health: 2 } },
  }
  const p = base[t.id]
  return {
    ...p,
    name: title,
    detail: need,
    profile: { ...p.profile, Description: title + '. ' + need + '.' },
  }
}
