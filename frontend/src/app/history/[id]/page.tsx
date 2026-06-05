import InspectionDetail from '@/components/history/InspectionDetail'

export default async function InspectionDetailPage({
  params,
}: {
  params: Promise<{ id: string }>
}) {
  const { id } = await params
  return <InspectionDetail id={Number(id)} />
}
