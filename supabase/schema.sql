create table if not exists public.app_data (
    dataset text not null,
    record_id text not null,
    data jsonb not null,
    updated_at timestamptz not null default now(),
    primary key (dataset, record_id)
);

alter table public.app_data enable row level security;

revoke all on public.app_data from anon, authenticated;
grant all on public.app_data to service_role;
