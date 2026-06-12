param(
    [string]$ZeekCleanedDir = "zeek_cleaned",
    [string]$Location = "US"
)

$ErrorActionPreference = "Stop"

# Project is inferred from the active gcloud configuration by default.
$ProjectId = (gcloud config get-value project 2>$null).Trim()
$DatasetId = "zeek_logs_20260524"
$SkipFiles = @(
    "ldap.log",
    "ldap_search.log",
    "weird.log",
    "packet_filter.log"
)

if ([string]::IsNullOrWhiteSpace($ProjectId)) {
    throw "No active gcloud project found. Run: gcloud config set project PROJECT_ID"
}

$root = Resolve-Path -LiteralPath $ZeekCleanedDir

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Exe,

        [Parameter(Mandatory = $true)]
        [string[]]$Args
    )

    & $Exe @Args
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: $Exe $($Args -join ' ')"
    }
}

Write-Host "Using project: $ProjectId"
Write-Host "Using dataset: $DatasetId"

& bq --project_id="$ProjectId" show --format=none "${ProjectId}:${DatasetId}" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Creating dataset ${ProjectId}:${DatasetId} in $Location"
    Invoke-CheckedCommand -Exe "bq" -Args @(
        "--project_id=$ProjectId",
        "mk",
        "--dataset",
        "--location=$Location",
        "${ProjectId}:${DatasetId}"
    )
}
else {
    Write-Host "Dataset already exists."
}

$files = Get-ChildItem -LiteralPath $root -Recurse -File -Filter "*.log" |
    Where-Object { $SkipFiles -notcontains $_.Name } |
    Sort-Object FullName

if (-not $files) {
    Write-Host "No .log files found to upload under $root."
    exit 0
}

$tableGroups = $files | Group-Object { [System.IO.Path]::GetFileNameWithoutExtension($_.Name) } | Sort-Object Name

foreach ($tableGroup in $tableGroups) {
    $tableName = $tableGroup.Name
    $tempFile = Join-Path $env:TEMP ("zeek_bq_{0}_{1}.ndjson" -f $tableName, [guid]::NewGuid().ToString("N"))

    try {
        Write-Host "Preparing $($tableGroup.Count) file(s) -> ${DatasetId}.${tableName}"
        $writer = [System.IO.StreamWriter]::new($tempFile, $false, [System.Text.UTF8Encoding]::new($false))

        try {
            foreach ($file in $tableGroup.Group) {
                $relativePath = [System.IO.Path]::GetRelativePath($root, $file.FullName)
                $sourcePcap = $relativePath.Split([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)[0]

                Write-Host "  Adding $($file.FullName) with source_pcap=$sourcePcap"

                $reader = [System.IO.File]::OpenText($file.FullName)
                try {
                    while (($line = $reader.ReadLine()) -ne $null) {
                        if ([string]::IsNullOrWhiteSpace($line)) {
                            continue
                        }

                        $record = $line | ConvertFrom-Json
                        if ($record.PSObject.Properties.Name -contains "source_pcap") {
                            $record.source_pcap = $sourcePcap
                        }
                        else {
                            $record | Add-Member -NotePropertyName "source_pcap" -NotePropertyValue $sourcePcap
                        }

                        $writer.WriteLine(($record | ConvertTo-Json -Compress -Depth 100))
                    }
                }
                finally {
                    $reader.Dispose()
                }
            }
        }
        finally {
            $writer.Dispose()
        }

        Write-Host "Uploading to ${ProjectId}:${DatasetId}.${tableName}"
        Invoke-CheckedCommand -Exe "bq" -Args @(
            "--project_id=$ProjectId",
            "load",
            "--source_format=NEWLINE_DELIMITED_JSON",
            "--autodetect",
            "--replace=false",
            "--schema_update_option=ALLOW_FIELD_ADDITION",
            "${ProjectId}:${DatasetId}.${tableName}",
            $tempFile
        )
    }
    finally {
        if (Test-Path -LiteralPath $tempFile) {
            Remove-Item -LiteralPath $tempFile -Force
        }
    }
}

Write-Host "Upload complete."
