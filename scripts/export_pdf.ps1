# Convert the generated report DOCX to PDF using Microsoft Word COM automation.
param(
    [string]$Docx = '',
    [string]$Pdf = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Docx) {
    $Docx = (Get-ChildItem -LiteralPath (Join-Path $root 'report') -Filter '*.docx' |
             Where-Object { $_.Name -notlike '~$*' } |
             Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
}
if (-not $Pdf)  { $Pdf  = [System.IO.Path]::ChangeExtension($Docx, '.pdf') }

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx)
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Repaginate()
    $doc.ExportAsFixedFormat($Pdf, 17)
    $doc.Close($false)
    "PDF saved: $Pdf"
} finally {
    $word.Quit()
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word)
}
