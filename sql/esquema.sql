CREATE DATABASE IF NOT EXISTS clasificador_requisitos CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE clasificador_requisitos;
CREATE TABLE IF NOT EXISTS requisitos (
    id INT AUTO_INCREMENT PRIMARY KEY,
    texto VARCHAR(1000) NOT NULL,
    categoria ENUM('funcional','seguridad','rendimiento','usabilidad') NOT NULL,
    huella CHAR(64) NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS clasificaciones (
    id INT AUTO_INCREMENT PRIMARY KEY,
    texto VARCHAR(1000) NOT NULL,
    modelo VARCHAR(40) NOT NULL,
    categoria ENUM('funcional','seguridad','rendimiento','usabilidad') NOT NULL,
    probabilidad DECIMAL(7,6) NOT NULL,
    fecha TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
