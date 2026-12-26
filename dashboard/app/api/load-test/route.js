import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

export const dynamic = 'force-dynamic'

export async function GET() {
  const headers = {'Cache-Control':'no-store'}
  try {
    const file = join(process.cwd(), '..', 'build', 'load_test.json')
    const data = JSON.parse(await readFile(file, 'utf8'))
    return Response.json(data, {headers})
  } catch (error) {
    if (error.code === 'ENOENT') return Response.json(null, {headers})
    return Response.json(null, {status:503, headers})
  }
}
