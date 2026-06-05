import useSWR from 'swr'
import { getInspections, getInspectionById } from '@/lib/api'
import type { HistoryResponse, Inspection } from '@/lib/types'

const fetcher = ([, params]: [string, Parameters<typeof getInspections>[0]]): Promise<HistoryResponse> =>
  getInspections(params)

export function useInspections(params: Parameters<typeof getInspections>[0] = {}) {
  const { data, error, isLoading, mutate } = useSWR(['inspections', params], fetcher, {
    refreshInterval: 0,
  })
  return {
    inspections: data?.items ?? ([] as Inspection[]),
    count: data?.count ?? 0,
    error,
    isLoading,
    mutate,
  }
}

const fetcherById = ([, id]: [string, number]) => getInspectionById(id)

export function useInspection(id: number) {
  const { data, error, isLoading } = useSWR(id ? ['inspection', id] : null, fetcherById)
  return { inspection: data, error, isLoading }
}
