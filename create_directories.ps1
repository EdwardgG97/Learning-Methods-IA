# Script para crear la estructura de directorios
$directories = @(
    "data\raw",
    "data\processed",
    "notebooks",
    "src\data",
    "src\features",
    "src\models",
    "tests",
    "reports\figures"
)

foreach ($dir in $directories) {
    $fullPath = Join-Path -Path $PSScriptRoot -ChildPath $dir
    if (-not (Test-Path -Path $fullPath)) {
        New-Item -ItemType Directory -Path $fullPath -Force | Out-Null
        Write-Host "Directorio creado: $fullPath"
    } else {
        Write-Host "El directorio ya existe: $fullPath"
    }
}

# Crear archivos __init__.py en los directorios de Python
$pythonDirs = @(
    "src",
    "src\data",
    "src\features",
    "src\models"
)

foreach ($dir in $pythonDirs) {
    $initFile = Join-Path -Path $PSScriptRoot -ChildPath "$dir\__init__.py"
    if (-not (Test-Path -Path $initFile)) {
        New-Item -ItemType File -Path $initFile -Force | Out-Null
        Write-Host "Archivo creado: $initFile"
    } else {
        Write-Host "El archivo ya existe: $initFile"
    }
}

Write-Host "Estructura de directorios creada exitosamente."
